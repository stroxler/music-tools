"""Deliberately broken calls. Run `pyrefly check docs/shape_errors.py` to see why."""

from __future__ import annotations

from torch import Tensor

from walking_bass.probability import landing_mass
from walking_bass.validation import score_batch


def scorer_example(
    logits: Tensor[[2, 4, 128]], pitches: Tensor[[2, 4]], mask: Tensor[[2, 3]]
) -> None:
    # The third argument must score exactly the same beats as the other two.
    score_batch(logits, pitches, mask)


def landing_example(proposals: Tensor[[2, 3, 128]], weights: Tensor[[3, 128]]) -> None:
    # This weight table has one row per candidate, not one per clip.
    landing_mass(proposals, weights)
