"""Absolute downbeat pitch histograms for the three playing registers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from jax import Array, numpy as jnp, vmap

if TYPE_CHECKING:
    from shape_extensions import IntVar

G_OPEN = 43
G_HARMONIC = 55


def string_register(pitch: int) -> int:
    return 0 if pitch < G_OPEN else (1 if pitch <= G_HARMONIC else 2)


def _smooth(pitches: Array[[128]]) -> Array[[128]]:
    kernel = jnp.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9
    return jnp.convolve(pitches, kernel, mode="same")


class RegisterPitch:
    def __init__(self, downbeats: list[list[int | None]]):
        observed: list[int] = []
        transitions: list[tuple[int, int]] = []
        for sequence in downbeats:
            observed.extend(pitch for pitch in sequence if pitch is not None)
            for previous, pitch in zip(sequence, sequence[1:]):
                if previous is not None and pitch is not None:
                    transitions.append((string_register(previous), pitch))
        pairs = jnp.asarray(transitions, dtype=jnp.int32).reshape(-1, 2)
        self.counts = jnp.zeros((3, 128)).at[pairs[:, 0], pairs[:, 1]].add(1)
        pitches = jnp.zeros(128).at[jnp.asarray(observed, dtype=jnp.int32)].add(1)
        self.marginal = _smooth(pitches) + 2
        smoothed = vmap(_smooth)(self.counts)
        rows = smoothed + 80 * self.marginal / self.marginal.sum()
        self.conditional = rows / rows.sum(axis=-1, keepdims=True)

    def by_register[Clip: IntVar](
        self, previous: Array[[Clip]]
    ) -> Array[[Clip, 128]]:
        bucket = (previous >= G_OPEN).astype(jnp.int32) + (previous > G_HARMONIC)
        return self.conditional[bucket]
