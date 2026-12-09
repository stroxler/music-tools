"""Chord-conditioned pitch priors fitted to annotated scores, not to GPT."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from .prepare import Beat, Chord
from .register_pitch import RegisterPitch
from .pitch_statistics import count_degrees, degree_marginals, scores_to_pitches

if TYPE_CHECKING:
    from shape_extensions import IntVar

LOW, HIGH = 28, 62
PITCHES = torch.arange(128)
PLAYABLE = (LOW <= PITCHES) & (PITCHES <= HIGH)


def quality(symbol: str) -> str:
    return symbol.split("/")[0].replace("(", "").replace(")", "")


class Harmony:
    """External statistical tables used with either neural generator."""

    def __init__(self, scores: list[list[list[Beat]]]):
        self.register_pitch = RegisterPitch(
            [[bar[0][0] if bar else None for bar in bars] for bars in scores]
        )
        self.index: dict[str, int] = {}
        observations: list[tuple[int, int, int]] = []
        # The signed interval histogram is shared across transposed keys.
        self.motion: Tensor[[255]] = torch.ones(255)
        self.transition_count = 0
        for bars in scores:
            previous = None
            for bar in bars:
                for beat, (pitch, chord) in enumerate(bar):
                    if pitch is None or chord is None:
                        continue
                    root, symbol, _ = chord
                    q = self.index.setdefault(quality(symbol), len(self.index))
                    observations.append((q, beat, (pitch - root) % 12))
                downbeat = bar[0][0] if bar else None
                if previous is not None and downbeat is not None:
                    self.motion[127 + downbeat - previous] += 1
                    self.transition_count += 1
                previous = downbeat
        self.note_count = len(observations)
        events = torch.tensor(observations, dtype=torch.long).reshape(-1, 3)
        counts = count_degrees(
            events[:, 0], events[:, 1], events[:, 2], len(self.index)
        )
        self.beat_blind, self.beat_aware, self.fallback = degree_marginals(counts)

    def weights(self, chord: Chord, beat: int | None) -> Tensor[[128]]:
        root, symbol, _ = chord
        q = self.index.get(quality(symbol))
        degree = self.fallback
        if q is not None:
            degree = self.beat_blind[q] if beat is None else self.beat_aware[q, beat]
        return scores_to_pitches(degree, root) * PLAYABLE

    def prior[Clip: IntVar](self, downbeat: Tensor[[Clip]]) -> Tensor[[Clip, 128]]:
        return self.motion[127 + PITCHES - downbeat[:, None]]
