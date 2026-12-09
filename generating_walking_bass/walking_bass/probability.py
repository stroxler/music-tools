"""Probability kernels shared by the decoders and the shape examples."""

from __future__ import annotations

from typing import TYPE_CHECKING

from jax import Array

if TYPE_CHECKING:
    from shape_extensions import IntVar


def finish_mass[Candidate: IntVar](
    next_pitch: Array[[Candidate, 128]],
    endpoint_weight: Array[[128]],
) -> Array[[Candidate]]:
    """One next-note distribution per candidate; score all landings at once."""
    return (next_pitch * endpoint_weight).sum(axis=-1)


def landing_mass[Clip: IntVar, Candidate: IntVar](
    next_pitch: Array[[Clip, Candidate, 128]],
    endpoint_weight: Array[[Clip, 128]],
) -> Array[[Clip, Candidate]]:
    """Each clip has its own ending preferences, shared across that clip's proposals."""
    if endpoint_weight.shape != (next_pitch.shape[0], 128):
        raise ValueError("Expected endpoint weights [Clip, 128] with one row per clip")
    return (next_pitch * endpoint_weight[:, None, :]).sum(axis=-1)


def backward_message[Pitch: IntVar](
    transition: Array[[Pitch, Pitch]],
    future_weight: Array[[Pitch]],
) -> Array[[Pitch]]:
    """Exact one-step lookahead for a finite-state Markov baseline, not for GPT.

    Rows are source pitches. Sum over destination pitches, retaining the source
    axis. Both axes have equal lengths, so a scalar-oracle test checks direction.
    """
    return transition @ future_weight
