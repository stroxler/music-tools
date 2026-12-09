"""NumPy oracles for model equations, independent of JAX's array kernels."""

import math

import jax
import numpy as np
from jax import numpy as jnp, random

from walking_bass.models import BOS, HistoryMLP, NoteGRU, make_model


def test_history_mlp_uses_oldest_to_newest_embeddings() -> None:
    model = make_model("mlp", 4, random.key(7))
    assert isinstance(model, HistoryMLP)
    notes = jnp.array([[BOS, 37, 40, 43, 48], [BOS, 41, 42, 45, 40]])
    embedding = np.asarray(model.embedding)
    hidden = model.hidden
    head = model.pitch_head
    hidden_weight, hidden_bias = map(np.asarray, (hidden.weight, hidden.bias))
    head_weight, head_bias = map(np.asarray, (head.weight, head.bias))
    expected = np.empty((2, 5, 128))
    for crop, row in enumerate(notes.tolist()):
        padded = [BOS, BOS, BOS] + row
        for beat in range(len(row)):
            window = padded[beat : beat + 4]
            activation = embedding[window].reshape(-1) @ hidden_weight + hidden_bias
            gelu = np.array([0.5 * x * (1 + math.erf(x / math.sqrt(2))) for x in activation])
            expected[crop, beat] = gelu @ head_weight + head_bias
    actual = jax.jit(lambda m, x: m(x))(model, notes)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_gru_candidate_resets_hidden_affine_output() -> None:
    model = make_model("gru", 4, random.key(13))
    assert isinstance(model, NoteGRU)
    notes = jnp.array([[BOS, 37, 40, 43], [BOS, 41, 42, 45]])
    embedding = np.asarray(model.embedding)
    iw, ib = map(np.asarray, (model.input_gates.weight, model.input_gates.bias))
    hw, hb = map(np.asarray, (model.state_gates.weight, model.state_gates.bias))
    ow, ob = map(np.asarray, (model.pitch_head.weight, model.pitch_head.bias))

    def sigmoid(x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-x))

    expected = np.empty((2, 4, 128))
    for crop, row in enumerate(notes.tolist()):
        h = np.zeros(64)
        for beat, pitch in enumerate(row):
            xr, xz, xn = np.split(embedding[pitch] @ iw + ib, 3)
            hr, hz, hn = np.split(h @ hw + hb, 3)
            r, z = sigmoid(xr + hr), sigmoid(xz + hz)
            h = (1 - z) * np.tanh(xn + r * hn) + z * h
            expected[crop, beat] = h @ ow + ob
    actual = jax.jit(lambda m, x: m(x))(model, notes)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
