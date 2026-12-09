from __future__ import annotations

import random

import jax
import numpy as np
import pytest
from jax import Array, numpy as jnp

from walking_bass.harmony import Harmony
from walking_bass.pitch_statistics import (
    count_degrees,
    degree_marginals,
    scores_to_pitches,
)
from walking_bass.probability import backward_message, finish_mass, landing_mass
from walking_bass.register_pitch import RegisterPitch


def test_scatter_bins_match_scalar_loop() -> None:
    rng = random.Random(127)
    data = [(rng.randrange(3), rng.randrange(4), rng.randrange(12)) for _ in range(73)]
    events = jnp.asarray(data)
    reference = np.zeros((3, 4, 12))
    for q, b, d in data:
        reference[q, b, d] += 1
    count = jax.jit(lambda q, b, d: count_degrees(q, b, d, 3))
    counts = count(events[:, 0], events[:, 1], events[:, 2])
    np.testing.assert_array_equal(counts, reference)
    blind, aware, global_prior = degree_marginals(counts)
    np.testing.assert_allclose(blind.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(aware.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(global_prior.sum(), 1, atol=1e-6)


def test_pitch_classes_rotated_not_octaves() -> None:
    on_root = jnp.zeros(12).at[0].set(1)
    actual = jnp.flatnonzero(scores_to_pitches(on_root, 5))
    assert actual.tolist() == list(range(5, 128, 12))


@pytest.mark.parametrize("clips,candidates", [(2, 3), (3, 3), (1, 7)])
def test_landing_weights_remain_with_their_clip(clips: int, candidates: int) -> None:
    rng = np.random.default_rng(7)
    raw = rng.random((clips, candidates, 128))
    proposal = raw / raw.sum(axis=-1, keepdims=True)
    weights = rng.random((clips, 128))
    actual = jax.jit(landing_mass)(jnp.asarray(proposal), jnp.asarray(weights))
    expected = [
        [sum(float(p * v) for p, v in zip(row, w, strict=True)) for row in sample]
        for sample, w in zip(proposal, weights, strict=True)
    ]
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    np.testing.assert_allclose(
        finish_mass(jnp.asarray(proposal[0]), jnp.asarray(weights[0])), expected[0], atol=1e-6
    )


def test_landing_rejects_a_broadcastable_but_misaligned_clip_axis() -> None:
    def from_untyped_caller(proposals: Array, weights: Array) -> None:
        landing_mass(proposals, weights)

    with pytest.raises(ValueError, match="one row per clip"):
        from_untyped_caller(jnp.ones((2, 3, 128)), jnp.ones((1, 128)))


def test_markov_message_uses_transition_rows_not_columns() -> None:
    p = jnp.array([[0.1, 0.9], [0.6, 0.4]])
    np.testing.assert_allclose(backward_message(p, jnp.array([0.0, 1.0])), [0.9, 0.4])


def test_harmony_keeps_signed_motion_and_playable_pitch_mask() -> None:
    harmony = Harmony([[[(40, (4, "7", "E7"))], [(45, (9, "7", "A7"))], [], [(38, None)]]])
    assert harmony.note_count == 2
    assert harmony.transition_count == 1
    priors = harmony.prior(jnp.array([40, 45]))
    assert priors[0, 45] == 2
    assert priors[1, 40] == 1
    weights = harmony.weights((4, "7", "E7"), 0)
    assert weights[40] == weights[52]
    assert weights[40] > weights[41]
    np.testing.assert_array_equal(jnp.flatnonzero(weights), jnp.arange(28, 63))
    np.testing.assert_allclose(Harmony([]).fallback, 1 / 12, atol=1e-6)


def test_register_pitch_counts_first_note_register_without_crossing_gaps() -> None:
    table = RegisterPitch([[42, 43, 55, 56, 127, None, 0], [42, 43]])
    expected = np.zeros((3, 128))
    expected[0, 43] = 2
    expected[1, 55] = expected[1, 56] = expected[2, 127] = 1
    np.testing.assert_array_equal(table.counts, expected)
    observed = np.bincount([42, 43, 55, 56, 127, 0, 42, 43], minlength=128)
    kernel = np.array([1, 2, 3, 2, 1]) / 9
    marginal = np.convolve(observed, kernel, mode="same") + 2
    rows = np.stack([np.convolve(row, kernel, mode="same") for row in expected])
    rows += 80 * marginal / marginal.sum()
    rows /= rows.sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(table.marginal, marginal, atol=1e-6)
    np.testing.assert_allclose(table.by_register(jnp.array([42, 43, 55, 56])), rows[[0, 1, 1, 2]], atol=1e-6)
