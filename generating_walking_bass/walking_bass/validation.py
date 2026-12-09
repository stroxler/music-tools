"""Shared scoring boundary for next-note and masked-note validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor

from .models import note_losses

if TYPE_CHECKING:
    from shape_extensions import IntVar


def score_batch[Clip: IntVar, Beat: IntVar](
    logits: Tensor[[Clip, Beat, 128]],
    pitches: Tensor[[Clip, Beat]],
    scored: Tensor[[Clip, Beat]],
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
    return (losses * scored).sum().item(), int(scored.sum().item())
