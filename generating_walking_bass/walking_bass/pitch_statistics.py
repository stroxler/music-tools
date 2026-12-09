"""Sufficient statistics and smoothing; no neural model is needed here."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from shape_extensions import Int, IntVar


def count_degrees[Event: IntVar, Quality: IntVar](
    quality: Tensor[[Event]],
    beat: Tensor[[Event]],
    degree: Tensor[[Event]],
    qualities: Int[Quality],
) -> Tensor[[Quality, 4, 12]]:
    """Bin each event by chord quality, metric beat, and semitone from the root."""
    flat_index = (4 * quality + beat) * 12 + degree
    counts = torch.zeros(qualities * 48).scatter_add(
        0, flat_index, torch.ones_like(degree, dtype=torch.float32)
    )
    return counts.reshape(qualities, 4, 12)


def degree_marginals[Quality: IntVar](
    counts: Tensor[[Quality, 4, 12]],
) -> tuple[Tensor[[Quality, 12]], Tensor[[Quality, 4, 12]], Tensor[[12]]]:
    """Return beat-blind, beat-aware, and global distributions over 12 degrees."""
    global_counts = counts.sum(dim=(0, 1)) + 1
    global_prior = global_counts / global_counts.sum()
    pooled = counts.sum(dim=1) + 12 * global_prior
    by_quality = pooled / pooled.sum(dim=-1, keepdim=True)
    # A sparse beat borrows 12 pseudo-observations from its own chord quality.
    conditional = counts + 12 * by_quality[:, None, :]
    return by_quality, conditional / conditional.sum(dim=-1, keepdim=True), global_prior


def scores_to_pitches(degree_weights: Tensor[[12]], root: int) -> Tensor[[128]]:
    """Lift a chroma prior to pitches. This assigns no preference among octaves."""
    return degree_weights[(torch.arange(128) - root) % 12]
