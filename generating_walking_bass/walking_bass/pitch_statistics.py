"""Sufficient statistics and smoothing; no neural model is needed here."""

from __future__ import annotations

from typing import TYPE_CHECKING

from jax import Array, numpy as jnp

if TYPE_CHECKING:
    from shape_extensions import Int, IntVar


def count_degrees[Event: IntVar, Quality: IntVar](
    quality: Array[[Event]],
    beat: Array[[Event]],
    degree: Array[[Event]],
    qualities: Int[Quality],
) -> Array[[Quality, 4, 12]]:
    """Bin each event by chord quality, metric beat, and semitone from the root."""
    counts = jnp.zeros((qualities, 4, 12), dtype=jnp.float32)
    return counts.at[quality, beat, degree].add(1.0)


def degree_marginals[Quality: IntVar](
    counts: Array[[Quality, 4, 12]],
) -> tuple[Array[[Quality, 12]], Array[[Quality, 4, 12]], Array[[12]]]:
    """Return beat-blind, beat-aware, and global distributions over 12 degrees."""
    global_counts = counts.sum(axis=(0, 1)) + 1
    global_prior = global_counts / global_counts.sum()
    pooled = counts.sum(axis=1) + 12 * global_prior
    by_quality = pooled / pooled.sum(axis=-1, keepdims=True)
    # A sparse beat borrows 12 pseudo-observations from its own chord quality.
    conditional = counts + 12 * by_quality[:, None, :]
    by_beat = conditional / conditional.sum(axis=-1, keepdims=True)
    return by_quality, by_beat, global_prior


def scores_to_pitches(degree_weights: Array[[12]], root: int) -> Array[[128]]:
    """Lift a chroma prior to pitches. This assigns no preference among octaves."""
    return degree_weights[(jnp.arange(128) - root) % 12]
