"""Shared scoring boundary for next-note and masked-note validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from jax import Array, numpy as jnp

from .models import note_losses

if TYPE_CHECKING:
    from shape_extensions import IntVar


def score_batch[Clip: IntVar, Beat: IntVar](
    logits: Array[[Clip, Beat, 128]],
    pitches: Array[[Clip, Beat]],
    scored: Array[[Clip, Beat]],
) -> tuple[float, int]:
    """Return summed nats and the count of valid positions, not a batch mean.

    Explicit eager checks keep the boundary safe even for untyped callers.
    Pitch/clip identity and which tunes were held out are separate invariants.
    """
    if (
        pitches.ndim != 2
        or logits.shape != (*pitches.shape, 128)
        or scored.shape != pitches.shape
    ):
        raise ValueError(
            "Expected logits [Clip, Beat, 128] and pitches/scored [Clip, Beat]"
        )
    losses = note_losses(logits, pitches)
    return float(jnp.where(scored, losses, 0.0).sum()), int(scored.sum())
