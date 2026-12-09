from __future__ import annotations

from typing import TYPE_CHECKING

from jax import Array
from jax import numpy as jnp
from numpy.testing import assert_allclose, assert_array_equal

from walking_bass.diffusion_bridges import denoise_core, fill_skeleton, masked_logits
from walking_bass.models import MASK
from walking_bass.sampling import KeyStream

if TYPE_CHECKING:
    from shape_extensions import IntVar


def uniform_pitch[Clip: IntVar, Beat: IntVar](
    notes: Array[[Clip, Beat]],
) -> Array[[Clip, Beat, 128]]:
    assert notes.shape[-1] <= 32
    return jnp.zeros((*notes.shape, 128))


def test_weights_share_one_axis_but_not_pitch_classes() -> None:
    logits = jnp.zeros((2, 3, 128))
    weights = jnp.ones((3, 128)).at[1, 36].set(0).at[2, 36].set(0.5)
    weighted = masked_logits(logits, weights)
    assert bool(jnp.isneginf(weighted[:, 1, 36]).all())
    assert_allclose(jnp.exp(weighted[:, 2, 36]), jnp.array([0.5, 0.5]))


def test_reveal_only_unpinned_notes_in_core() -> None:
    pitches = jnp.array([[MASK, 45, MASK, MASK]])
    weights = jnp.zeros((4, 128)).at[:, 40].set(1)
    center = jnp.array([False, True, True, False])
    result = denoise_core(uniform_pitch, pitches, weights, center, KeyStream(1))
    assert_array_equal(result, jnp.array([[MASK, 45, 40, MASK]]))


def test_windows_preserve_skeleton_and_final_downbeat() -> None:
    skeleton = jnp.array([[40, 41] * 16 + [42], [43, 44] * 16 + [45]])
    weights = jnp.zeros((129, 128)).at[:, 39].set(1)
    pitches = fill_skeleton(uniform_pitch, skeleton, weights, 32, 2)
    assert_array_equal(pitches[:, ::4], skeleton)
    assert bool((pitches[:, jnp.arange(129) % 4 != 0] == 39).all())
