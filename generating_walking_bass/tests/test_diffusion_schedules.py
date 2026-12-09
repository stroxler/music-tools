from __future__ import annotations

from typing import TYPE_CHECKING

from jax import Array
from jax import numpy as jnp
from numpy.testing import assert_allclose, assert_array_equal

from walking_bass.diffusion_schedules import (
    LENGTH,
    bar_order,
    powers_of_two,
    refine_two_bars,
    register_bias,
    reveal,
)
from walking_bass.models import MASK
from walking_bass.register_pitch import RegisterPitch
from walking_bass.sampling import KeyStream

if TYPE_CHECKING:
    from shape_extensions import IntVar


def uniform_pitch[Clip: IntVar, Beat: IntVar](
    notes: Array[[Clip, Beat]],
) -> Array[[Clip, Beat, 128]]:
    assert notes.shape[-1] <= 32
    return jnp.zeros((*notes.shape, 128))


def test_hierarchy_covers_every_position_and_reveals_downbeats_first() -> None:
    groups = powers_of_two(LENGTH)
    assert_array_equal(jnp.stack(groups).sum(axis=0), jnp.ones(LENGTH, dtype=jnp.int32))
    assert jnp.where(groups[0])[0].tolist() == list(range(0, LENGTH, 16))
    assert_array_equal(jnp.stack(groups[:3]).any(axis=0), jnp.arange(LENGTH) % 4 == 0)


def test_parallel_orders_leave_downbeats_unchanged() -> None:
    notes = jnp.full((2, LENGTH), MASK).at[:, ::4].set(43)
    weights = jnp.zeros((LENGTH, 128)).at[:, 40].set(1)
    for schedule in (((1, 2, 3),), ((2,), (1, 3)), ((3,), (2,), (1,))):
        out = reveal(
            uniform_pitch, notes, weights, bar_order(LENGTH, schedule), KeyStream(1)
        )
        assert bool((out[:, ::4] == 43).all())
        assert bool((out[:, jnp.arange(LENGTH) % 4 != 0] == 40).all())


def test_block_refinement_rewrites_body_but_never_the_terminal_note() -> None:
    notes = jnp.full((2, LENGTH), 43)
    weights = jnp.zeros((LENGTH, 128)).at[:, 40].set(1)
    out = refine_two_bars(uniform_pitch, notes, weights, KeyStream(2))
    assert bool((out[:, :-1] == 40).all())
    assert bool((out[:, -1] == 43).all())


def test_register_bias_uses_only_nearest_known_earlier_downbeat() -> None:
    prior = RegisterPitch([[36, 40], [48, 49], [60, 62]])
    notes = jnp.full((2, 13), MASK).at[0, 0].set(36).at[0, 8].set(60).at[1, 4].set(48)
    bias = register_bias(notes, prior)
    marginal = jnp.sqrt(prior.marginal / prior.marginal.sum())
    low, middle, high = jnp.sqrt(prior.by_register(jnp.array([36, 48, 60])))
    assert_allclose(bias[0, ::4], jnp.stack((marginal, low, low, high)))
    assert_allclose(bias[1, ::4], jnp.stack((marginal, marginal, middle, middle)))
    assert bool((bias[:, jnp.arange(13) % 4 != 0] == 1).all())
