"""Train-only pitch transposition; note order and signed intervals stay intact."""

from __future__ import annotations

from typing import TYPE_CHECKING

from jax import Array, numpy as jnp, random

if TYPE_CHECKING:
    from shape_extensions import IntVar

LOW_E = 28  # E1, open E on a standard four-string bass.
HIGH_D = 62  # D4, above the G3 octave harmonic on the open G string.
FOURTH = 5  # Semitones in a perfect fourth.


def transpose_batch[Batch: IntVar, Beat: IntVar](
    pitches: Array[[Batch, Beat]], key: Array[[]],
) -> tuple[Array[[Batch, Beat]], Array[[Batch, 1]]]:
    """Choose one shift uniformly per crop, among legal shifts and no change."""
    shifts = jnp.arange(-FOURTH, FOURTH + 1)
    lowest = pitches.min(axis=1, keepdims=True)
    highest = pitches.max(axis=1, keepdims=True)
    legal = (lowest + shifts >= LOW_E) & (highest + shifts <= HIGH_D)
    # Keep every real crop eligible unchanged, even if it extends beyond the
    # augmentation range. Only synthetic copies must respect it.
    eligible = legal | (shifts == 0)
    logits = jnp.where(eligible, 0.0, -jnp.inf)
    choice = (random.categorical(key, logits, axis=-1) - FOURTH)[:, None]
    return pitches + choice, choice
