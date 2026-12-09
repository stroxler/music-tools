from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import pytest
from jax import Array, nn, random
from jax import numpy as jnp
from numpy.testing import assert_allclose, assert_array_equal

from walking_bass.backward_audition import backward_chart, sounding_chart
from walking_bass.models import BOS, make_model
from walking_bass.prepare import Chord
from walking_bass.steer import PLAYABLE, Harmony, Sampler

if TYPE_CHECKING:
    from shape_extensions import IntVar


def uniform_pitch[Clip: IntVar, Beat: IntVar](
    prefix: Array[[Clip, Beat]],
) -> Array[[Clip, Beat, 128]]:
    return jnp.zeros((*prefix.shape, 128))


def test_backward_chart_preserves_each_beats_chord() -> None:
    a, b, c = (0, "7", "C7"), (2, "m7", "Dm7"), (7, "7", "G7")
    forward = [[a, a, a, b], [b, b, c, c], [a] * 4]
    backward = backward_chart(forward)
    assert backward == [[a, c, c, b], [b, b, a, a], [a]]
    assert sounding_chart(backward) == sounding_chart(forward)[::-1]


def test_bridges_keep_terminal_anchor_in_both_directions() -> None:
    chord = (0, "7", "C7")
    chart = [[chord] * 4 for _ in range(3)]
    sampler = Sampler(uniform_pitch, 16, Harmony([]), 4)
    skeleton = jnp.array([[36, 43, 48]])
    for backward in (False, True):
        oriented = jnp.flip(skeleton, axis=1) if backward else skeleton
        start = jnp.concatenate((jnp.array([[BOS]]), oriented[:, :1]), axis=1)
        result, _ = sampler.bridges(
            start,
            backward_chart(chart) if backward else chart,
            seed=1,
            targets=oriented,
            harmonic_fills=True,
            backward_meter=backward,
        )
        sounding = jnp.flip(result, axis=1) if backward else result
        assert sounding.shape == (1, 9)
        assert_array_equal(sounding[:, ::4], skeleton)


@pytest.mark.parametrize("name", ["gru", "gpt"])
def test_right_padding_preserves_causal_prefix_probabilities(name: str) -> None:
    model = make_model(name, 8, random.key(42))
    sampler = Sampler(model, 8, Harmony([]), 4)
    row = jnp.array([[BOS, 35, 40, 44, 52, 60, 50, 55, 36, 48]])
    for length in (1, 4, 8, 10):
        prefix = row[:, :length]
        logits = model(prefix[:, -8:])[:, -1]
        expected = nn.softmax(jnp.where(PLAYABLE, logits, -jnp.inf), axis=-1)
        assert_allclose(sampler.probabilities(prefix), expected, rtol=1e-5, atol=1e-7)


def test_full_chorus_reuses_one_context_width_per_batch_size() -> None:
    traced: list[tuple[int, ...]] = []

    @jax.jit
    def predict[Clip: IntVar, Beat: IntVar](
        prefix: Array[[Clip, Beat]],
    ) -> Array[[Clip, Beat, 128]]:
        traced.append(prefix.shape)
        return uniform_pitch(prefix)

    chord: Chord = (0, "7", "C7")
    chart = [[chord] * 4 for _ in range(33)]
    sampler = Sampler(predict, 32, Harmony([]), 4)
    initial = sampler.initial(chart, 2, 617)
    assert sampler.sequential(initial, chart, True, 619).shape == (2, 129)
    skeleton = sampler.skeleton(initial, chart, 618)
    samples, _ = sampler.bridges(
        initial, chart, seed=619, targets=skeleton, harmonic_fills=True
    )
    assert_array_equal(samples[:, ::4], skeleton)
    assert traced == [(2, 32), (8, 32)]


def test_sampler_rejects_empty_support() -> None:
    with pytest.raises(ValueError, match="empty"):
        Sampler.draw(jnp.array([[1.0, 0.0], [0.0, 0.0]]), random.key(1))
