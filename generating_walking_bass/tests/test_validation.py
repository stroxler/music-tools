import math

import pytest
import torch

from walking_bass.validation import score_batch


def test_sum_loss_and_count_selected_beats() -> None:
    logits = torch.zeros(2, 3, 128)
    pitches = torch.zeros(2, 3, dtype=torch.long)
    selected = torch.tensor([[True, False, True], [False, False, True]])
    total, count = score_batch(logits, pitches, selected)
    assert count == 3
    assert total == pytest.approx(3 * math.log(128))


def test_untyped_input_with_misaligned_beat_axis() -> None:
    # No static annotations are required to get a useful boundary error.
    logits = torch.zeros(2, 3, 128)
    pitches = torch.zeros(2, 3, dtype=torch.long)
    selected = torch.ones(2, 1, dtype=torch.bool)

    def from_untyped_caller(
        logits: torch.Tensor, pitches: torch.Tensor, selected: torch.Tensor
    ) -> tuple[float, int]:
        return score_batch(logits, pitches, selected)

    with pytest.raises(ValueError, match="Clip, Beat"):
        from_untyped_caller(logits, pitches, selected)
