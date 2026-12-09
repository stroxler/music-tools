import pytest
import torch

from walking_bass.models import BOS
from walking_bass.practice import (
    CYCLE,
    strategic_plan,
    steps,
    triad_only,
    triad_with_approach,
    validate_clips,
)
from walking_bass.prepare import Chord
from walking_bass.steer import Harmony, Sampler

C7: Chord = (0, "7", "C7")
AM7B5: Chord = (9, "m7b5", "Am7b5")


def test_step_mask_excludes_repetition_and_leap() -> None:
    mask = steps(torch.tensor([40, BOS]), C7, 1)
    assert torch.where(mask[0])[0].tolist() == [38, 39, 41, 42]
    assert bool(mask[1].all())


def test_triad_uses_local_quality_and_beat_four_exception() -> None:
    previous = torch.tensor([40])
    strict = triad_only(previous, AM7B5, 3)
    assert torch.where(strict[0, :12])[0].tolist() == [0, 3, 9]
    assert bool(triad_with_approach(previous, AM7B5, 3).all())
    torch.testing.assert_close(triad_with_approach(previous, AM7B5, 0), strict)


class UniformPitch(torch.nn.Module):
    def forward(self, prefix: torch.Tensor) -> torch.Tensor:
        return torch.zeros((*prefix.shape, 128))


@pytest.mark.parametrize("rule", [steps, triad_only, triad_with_approach])
def test_masks_reach_the_output_and_terminal_downbeat(rule) -> None:
    chart = [[C7, C7, AM7B5, AM7B5], [AM7B5, AM7B5, C7, C7], [AM7B5] * 4]
    sampler = Sampler(UniformPitch(), 16, Harmony([]), 8)
    initial = torch.tensor([[BOS, 36], [BOS, 48]])
    clips, _ = sampler.bridges(
        initial, chart, seed=41, targets=None, harmonic_fills=True, rule=rule
    )
    assert clips.shape == (2, 9)
    validate_clips(clips, chart, rule)
    invalid = clips.clone()
    invalid[0, -1] = 62 if rule is not steps else (62 if clips[0, -2] < 45 else 28)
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
    initial = torch.tensor([[BOS, 36], [BOS, 48]])
    sampler = Sampler(UniformPitch(), 16, Harmony([]), 96)
    clips, _ = sampler.bridges(
        initial, chart, seed=1, targets=None, harmonic_fills=True, practice_plan=plan
    )
    # The interval into the first stepwise bar is stepwise too.
    assert bool(((clips[:, 4] - clips[:, 3]).abs() <= 2).all())
    assert bool(((clips[:, 4] - clips[:, 3]).abs() >= 1).all())
    validate_clips(clips, chart, plan=plan)
