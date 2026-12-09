"""Chord-conditioned pitch priors fitted to annotated scores, not to GPT."""

from __future__ import annotations

from typing import TYPE_CHECKING

from jax import Array, numpy as jnp

from .pitch_statistics import count_degrees, degree_marginals, scores_to_pitches
from .prepare import Beat, Chord
from .register_pitch import RegisterPitch

if TYPE_CHECKING:
    from shape_extensions import IntVar

LOW, HIGH = 28, 62
PITCHES = jnp.arange(128)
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
        intervals: list[int] = []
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
                    intervals.append(127 + downbeat - previous)
                previous = downbeat
        # The signed interval histogram is shared across transposed keys.
        self.motion = jnp.ones(255).at[jnp.asarray(intervals, dtype=jnp.int32)].add(1)
        self.transition_count = len(intervals)
        self.note_count = len(observations)
        events = jnp.asarray(observations, dtype=jnp.int32).reshape(-1, 3)
        counts = count_degrees(
            events[:, 0], events[:, 1], events[:, 2], len(self.index)
        )
        self.beat_blind, self.beat_aware, self.fallback = degree_marginals(counts)

    def weights(self, chord: Chord, beat: int | None) -> Array[[128]]:
        root, symbol, _ = chord
        q = self.index.get(quality(symbol))
        degree = self.fallback
        if q is not None:
            degree = self.beat_blind[q] if beat is None else self.beat_aware[q, beat]
        return scores_to_pitches(degree, root) * PLAYABLE

    def prior[Clip: IntVar](self, downbeat: Array[[Clip]]) -> Array[[Clip, 128]]:
        return self.motion[127 + PITCHES - downbeat[:, None]]
