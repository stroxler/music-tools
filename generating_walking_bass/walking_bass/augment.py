"""Train-only pitch transposition; note order and signed intervals stay intact."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from shape_extensions import IntVar

LOW_E = 28  # E1, open E on a standard four-string bass.
HIGH_D = 62  # D4, above the G3 octave harmonic on the open G string.
FOURTH = 5  # Semitones in a perfect fourth.


def transpose_batch[Batch: IntVar, Beat: IntVar](
    pitches: Tensor[[Batch, Beat]],
    rng: torch.Generator,
) -> tuple[Tensor[[Batch, Beat]], Tensor[[Batch, 1]]]:
    """Choose one shift uniformly per crop, among legal shifts and no change."""
    shifts = torch.arange(-FOURTH, FOURTH + 1)
    lowest = pitches.amin(dim=1, keepdim=True)
    highest = pitches.amax(dim=1, keepdim=True)
    legal = (lowest + shifts >= LOW_E) & (highest + shifts <= HIGH_D)
    # Keep every real crop eligible unchanged, even if it extends beyond the
    # augmentation range. Only synthetic copies must respect it.
    eligible = legal | (shifts == 0)
    choice = torch.multinomial(eligible.float(), 1, generator=rng) - FOURTH
    return pitches + choice, choice
