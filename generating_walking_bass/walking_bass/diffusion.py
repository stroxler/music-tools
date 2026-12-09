"""Absorbing-mask diffusion on a short pitch sequence (D3PM-style)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from .models import MASK

if TYPE_CHECKING:
    from shape_extensions import IntVar


def corrupt[Batch: IntVar, Beat: IntVar](
    clean: Tensor[[Batch, Beat]],
    mask_fraction: Tensor[[Batch, 1]],
    noise: Tensor[[Batch, Beat]],
) -> tuple[Tensor[[Batch, Beat]], Tensor[[Batch, Beat]]]:
    # One noise level per example; independent coin tosses across positions.
    hidden = noise < mask_fraction
    return clean.masked_fill(hidden, MASK), hidden


def training_example[Batch: IntVar, Beat: IntVar](
    clean: Tensor[[Batch, Beat]],
    rng: torch.Generator,
) -> tuple[Tensor[[Batch, Beat]], Tensor[[Batch, Beat]]]:
    noise = torch.rand(clean.shape, generator=rng)
    level = torch.rand((clean.shape[0], 1), generator=rng)
    # Match the fully masked starting state on a fraction of the training examples.
    level = torch.where(level >= 0.9, 1.0, level / 0.9)
    return corrupt(clean, level, noise)


def sample_pitches[Batch: IntVar, Beat: IntVar](
    logits: Tensor[[Batch, Beat, 128]],
    rng: torch.Generator,
) -> Tensor[[Batch, Beat]]:
    flat = logits.flatten(0, 1).softmax(dim=-1)  # [Batch * Beat, Pitch]
    draws = torch.multinomial(flat, 1, generator=rng)
    return draws.reshape(logits.shape[0], logits.shape[1])


@torch.no_grad()
def denoise[Batch: IntVar, Beat: IntVar](
    model: torch.nn.Module,
    notes: Tensor[[Batch, Beat]],
    rng: torch.Generator,
    steps: int = 8,
) -> Tensor[[Batch, Beat]]:
    """Approximate reverse process: reveal random positions, never revise a reveal."""
    if steps < 1:
        raise ValueError("steps must be positive")
    reveal_order = torch.rand(notes.shape, generator=rng)
    for step in range(1, steps + 1):
        proposals = sample_pitches(model(notes), rng)
        reveal = (notes == MASK) & (reveal_order < step / steps)
        # Visible notes (including user pins) never change.
        notes = torch.where(reveal, proposals, notes)
    return notes
