"""Absorbing-mask diffusion on a short pitch sequence (D3PM-style)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from jax import Array, lax, numpy as jnp, random

from .models import MASK, PitchModel

if TYPE_CHECKING:
    from shape_extensions import IntVar


def corrupt[Batch: IntVar, Beat: IntVar](
    clean: Array[[Batch, Beat]],
    level: Array[[Batch, 1]],
    noise: Array[[Batch, Beat]],
) -> tuple[Array[[Batch, Beat]], Array[[Batch, Beat]]]:
    # One noise level per example; independent coin tosses across positions.
    hidden = noise < level
    return jnp.where(hidden, MASK, clean), hidden


def training_example[Batch: IntVar, Beat: IntVar](
    clean: Array[[Batch, Beat]], key: Array[[]],
) -> tuple[Array[[Batch, Beat]], Array[[Batch, Beat]]]:
    noise_key, level_key = random.split(key)
    noise = random.uniform(noise_key, clean.shape)
    level = random.uniform(level_key, (clean.shape[0], 1))
    # Match the fully masked starting state on 10% of training examples.
    level = jnp.where(level >= 0.9, 1.0, level / 0.9)
    return corrupt(clean, level, noise)


def sample_pitches[Batch: IntVar, Beat: IntVar](
    logits: Array[[Batch, Beat, 128]], key: Array[[]],
) -> Array[[Batch, Beat]]:
    return random.categorical(key, logits, axis=-1)


def denoise[Batch: IntVar, Beat: IntVar](
    model: PitchModel,
    notes: Array[[Batch, Beat]],
    key: Array[[]],
    steps: int = 8,
) -> Array[[Batch, Beat]]:
    """Approximate reverse process: reveal random positions, never revise a reveal."""
    if steps < 1:
        raise ValueError("steps must be positive")
    order_key, sample_key = random.split(key)
    reveal_order = random.uniform(order_key, notes.shape)

    def reveal_step(
        step: Array[[]], current: Array[[Batch, Beat]]
    ) -> Array[[Batch, Beat]]:
        proposals = sample_pitches(model(current), random.fold_in(sample_key, step))
        reveal = (current == MASK) & (reveal_order < step / steps)
        # Visible notes (including user pins) never change.
        return jnp.where(reveal, proposals.astype(current.dtype), current)

    return lax.fori_loop(1, steps + 1, reveal_step, notes)
