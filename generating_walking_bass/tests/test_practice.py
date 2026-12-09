from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from jax import Array
from jax import numpy as jnp
from numpy.testing import assert_array_equal

from walking_bass.models import BOS
from walking_bass.practice import (
    CYCLE,
    steps,
    strategic_plan,
    triad_only,
    triad_with_approach,
    validate_clips,
)
from walking_bass.prepare import Chord
from walking_bass.steer import Harmony, NoteRule, Sampler

if TYPE_CHECKING:
    from shape_extensions import IntVar

C7: Chord = (0, "7", "C7")
AM7B5: Chord = (9, "m7b5", "Am7b5")


def test_step_mask_excludes_repetition_and_leap() -> None:
    mask = steps(jnp.array([40, BOS]), C7, 1)
    assert jnp.where(mask[0])[0].tolist() == [38, 39, 41, 42]
    assert bool(mask[1].all())


def test_triad_uses_local_quality_and_beat_four_exception() -> None:
    previous = jnp.array([40])
    strict = triad_only(previous, AM7B5, 3)
    assert jnp.where(strict[0, :12])[0].tolist() == [0, 3, 9]
    assert bool(triad_with_approach(previous, AM7B5, 3).all())
    assert_array_equal(triad_with_approach(previous, AM7B5, 0), strict)


def uniform_pitch[Clip: IntVar, Beat: IntVar](
    prefix: Array[[Clip, Beat]],
) -> Array[[Clip, Beat, 128]]:
    return jnp.zeros((*prefix.shape, 128))


@pytest.mark.parametrize("rule", [steps, triad_only, triad_with_approach])
def test_masks_reach_the_output_and_terminal_downbeat(rule: NoteRule) -> None:
    chart = [[C7, C7, AM7B5, AM7B5], [AM7B5, AM7B5, C7, C7], [AM7B5] * 4]
    sampler = Sampler(uniform_pitch, 16, Harmony([]), 8)
    initial = jnp.array([[BOS, 36], [BOS, 48]])
    clips, _ = sampler.bridges(
        initial, chart, seed=41, targets=None, harmonic_fills=True, rule=rule
    )
    assert clips.shape == (2, 9)
    validate_clips(clips, chart, rule)
    invalid_pitch = 62 if rule is not steps or clips[0, -2] < 45 else 28
    invalid = clips.at[0, -1].set(invalid_pitch)
    with pytest.raises(ValueError, match="index 8"):
        validate_clips(invalid, chart, rule)


@pytest.mark.parametrize("block", (2, 4))
def test_strategy_covers_one_chorus_and_next_triadded_downbeat(block: int) -> None:
    plan, names = strategic_plan(block, 32)
    assert names[:-1] == [name for name in CYCLE for _ in range(block)] * (
        32 // (4 * block)
    )
    assert names[-1] == CYCLE[0]
    assert [i for i, setting in enumerate(plan) if not setting.weight_beat_four] == [
        i for i, name in enumerate(names) if name == "Crunchy triad"
    ]


def test_landing_uses_incoming_exercise() -> None:
    chord: Chord = (0, "7", "C7")
    plan, _ = strategic_plan(1, 4)
    chart = [[chord] * 4 for _ in range(5)]
    initial = jnp.array([[BOS, 36], [BOS, 48]])
    sampler = Sampler(uniform_pitch, 16, Harmony([]), 96)
    clips, _ = sampler.bridges(
        initial, chart, seed=1, targets=None, harmonic_fills=True, practice_plan=plan
    )
    # The interval into the first stepwise bar is stepwise too.
    interval = jnp.abs(clips[:, 4] - clips[:, 3])
    assert bool(((1 <= interval) & (interval <= 2)).all())
    validate_clips(clips, chart, plan=plan)
