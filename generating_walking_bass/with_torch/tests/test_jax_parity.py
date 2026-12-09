import numpy as np
import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("jax")
pytest.importorskip("jaxtyping")
pytest.importorskip("beartype")

import jax.numpy as jnp
from jaxtyping import TypeCheckError

from walking_bass import jax_kernels as j
from walking_bass.models import BOS, HistoryMLP
from walking_bass.pitch_statistics import count_degrees, degree_marginals
from walking_bass.probability import backward_message, landing_mass


def test_statistics_and_constraints_agree() -> None:
    events = torch.tensor([[0, 1, 7], [2, 3, 3], [0, 1, 7], [2, 0, 11]])
    torch_counts = count_degrees(events[:, 0], events[:, 1], events[:, 2], 3)
    a = jnp.asarray(events.numpy())
    jax_counts = j.count_degrees(a[:, 0], a[:, 1], a[:, 2], jnp.zeros((3, 4, 12)))
    np.testing.assert_array_equal(jax_counts, torch_counts.numpy())
    for one, other in zip(
        j.degree_marginals(jax_counts), degree_marginals(torch_counts), strict=True
    ):
        np.testing.assert_allclose(one, other.numpy(), atol=1e-6)
    probability = torch.rand(2, 3, 128).softmax(-1)
    weight = torch.rand(2, 128)
    np.testing.assert_allclose(
        j.landing_mass(jnp.asarray(probability.numpy()), jnp.asarray(weight.numpy())),
        landing_mass(probability, weight).numpy(),
        atol=1e-6,
    )
    transition, future = (
        torch.tensor([[0.1, 0.9], [0.6, 0.4]]),
        torch.tensor([0.0, 1.0]),
    )
    np.testing.assert_allclose(
        j.backward_message(
            jnp.asarray(transition.numpy()), jnp.asarray(future.numpy())
        ),
        backward_message(transition, future).numpy(),
        atol=1e-6,
    )


def test_one_mlp_with_shared_parameter_values() -> None:
    torch.manual_seed(7)
    model = HistoryMLP(4)
    notes = torch.tensor([[BOS, 37, 40, 43, 48], [BOS, 41, 42, 45, 40]])
    history = F.pad(notes, (3, 0), value=BOS).unfold(1, 4, 1)
    with torch.no_grad():
        hidden_bias, head_bias = model.hidden.bias, model.pitch_head.bias
        assert hidden_bias is not None and head_bias is not None
        params = (
            model.embedding.weight,
            model.hidden.weight.T,
            hidden_bias,
            model.pitch_head.weight.T,
            head_bias,
        )
        actual = j.history_mlp(
            jnp.asarray(history.numpy()), *(jnp.asarray(p.numpy()) for p in params)
        )
        np.testing.assert_allclose(actual, model(notes).numpy(), atol=5e-6)


def test_jax_landing_rejects_misaligned_clips_at_runtime() -> None:
    with pytest.raises(TypeCheckError):
        j.landing_mass(jnp.ones((2, 3, 128)), jnp.ones((3, 128)))
