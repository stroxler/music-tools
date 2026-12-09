import torch

from walking_bass.diffusion_schedules import (
    LENGTH,
    bar_order,
    powers_of_two,
    refine_two_bars,
    reveal,
)
from walking_bass.models import MASK


class UniformPitch(torch.nn.Module):
    def forward(self, notes: torch.Tensor) -> torch.Tensor:
        assert notes.shape[-1] <= 32
        return torch.zeros((*notes.shape, 128))


def test_hierarchy_covers_every_position_and_reveals_downbeats_first() -> None:
    groups = powers_of_two(LENGTH)
    torch.testing.assert_close(
        torch.stack(groups).sum(0), torch.ones(LENGTH, dtype=torch.long)
    )
    assert torch.where(groups[0])[0].tolist() == list(range(0, LENGTH, 16))
    torch.testing.assert_close(
        torch.stack(groups[:3]).any(0), torch.arange(LENGTH) % 4 == 0
    )


def test_parallel_orders_leave_downbeats_unchanged() -> None:
    notes = torch.full((2, LENGTH), MASK)
    notes[:, ::4] = 43
    weights = torch.zeros((LENGTH, 128))
    weights[:, 40] = 1
    for schedule in (((1, 2, 3),), ((2,), (1, 3)), ((3,), (2,), (1,))):
        out = reveal(
            UniformPitch(),
            notes,
            weights,
            bar_order(LENGTH, schedule),
            torch.Generator().manual_seed(1),
        )
        assert bool((out[:, ::4] == 43).all())
        assert bool((out[:, torch.arange(LENGTH) % 4 != 0] == 40).all())


def test_block_refinement_rewrites_body_but_never_the_terminal_note() -> None:
    notes = torch.full((2, LENGTH), 43)
    weights = torch.zeros((LENGTH, 128))
    weights[:, 40] = 1
    out = refine_two_bars(
        UniformPitch(), notes, weights, torch.Generator().manual_seed(2)
    )
    assert bool((out[:, :-1] == 40).all())
    assert bool((out[:, -1] == 43).all())
