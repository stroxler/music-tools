"""Probability kernels shared by the decoders and the shape examples."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from shape_extensions import IntVar


def finish_mass[Candidate: IntVar](
    next_pitch: Tensor[[Candidate, 128]],
    endpoint_weight: Tensor[[128]],
) -> Tensor[[Candidate]]:
    """One next-note distribution per candidate; score all landings at once."""
    return (next_pitch * endpoint_weight).sum(dim=-1)


def landing_mass[Clip: IntVar, Candidate: IntVar](
    next_pitch: Tensor[[Clip, Candidate, 128]],
    endpoint_weight: Tensor[[Clip, 128]],
) -> Tensor[[Clip, Candidate]]:
    """Each clip has its own ending preferences, shared across that clip's proposals."""
    return (next_pitch * endpoint_weight[:, None, :]).sum(dim=-1)


def backward_message[Pitch: IntVar](
    transition: Tensor[[Pitch, Pitch]],
    future_weight: Tensor[[Pitch]],
) -> Tensor[[Pitch]]:
    """Exact one-step lookahead for a finite-state Markov baseline, not for GPT.

    Rows are source pitches. Sum over destination pitches, retaining the source
    axis. Both axes have equal lengths, so a scalar-oracle test checks direction.
    """
    return transition @ future_weight
