"""Deliberately broken calls. Run `pyrefly check docs/shape_errors.py` to see why."""

from __future__ import annotations

from jax import Array

from walking_bass.probability import landing_mass
from walking_bass.validation import score_batch


def scorer_example(
    logits: Array[[2, 4, 128]], pitches: Array[[2, 4]], mask: Array[[2, 3]]
) -> None:
    # The third argument must score exactly the same beats as the other two.
    score_batch(logits, pitches, mask)


def landing_example(proposals: Array[[2, 3, 128]], weights: Array[[3, 128]]) -> None:
    # This weight table has one row per candidate, not one per clip.
    landing_mass(proposals, weights)
