"""Absolute downbeat pitch histograms for the three playing registers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from shape_extensions import IntVar

G_OPEN = 43
G_HARMONIC = 55


def string_register(pitch: int) -> int:
    return 0 if pitch < G_OPEN else (1 if pitch <= G_HARMONIC else 2)


class RegisterPitch:
    def __init__(self, downbeats: list[list[int | None]]):
        self.counts = torch.zeros((3, 128))
        pitches = torch.zeros(128)
        for sequence in downbeats:
            for pitch in sequence:
                if pitch is not None:
                    pitches[pitch] += 1
            for previous, pitch in zip(sequence, sequence[1:]):
                if previous is not None and pitch is not None:
                    self.counts[string_register(previous), pitch] += 1
        kernel = torch.tensor([[[1.0, 2.0, 3.0, 2.0, 1.0]]]) / 9
        self.marginal = (
            torch.nn.functional.conv1d(pitches[None, None], kernel, padding=2)[0, 0] + 2
        )
        smoothed = torch.nn.functional.conv1d(self.counts[:, None], kernel, padding=2)[
            :, 0
        ]
        rows = smoothed + 80 * self.marginal / self.marginal.sum()
        self.conditional = rows / rows.sum(dim=-1, keepdim=True)

    def by_register[Clip: IntVar](
        self, previous: Tensor[[Clip]]
    ) -> Tensor[[Clip, 128]]:
        bucket = (previous >= G_OPEN).long() + (previous > G_HARMONIC).long()
        return self.conditional[bucket]
