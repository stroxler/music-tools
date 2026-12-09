import torch

from walking_bass.diffusion_bridges import denoise_core, fill_skeleton, masked_logits
from walking_bass.models import MASK


class UniformPitch(torch.nn.Module):
    def forward(self, notes: torch.Tensor) -> torch.Tensor:
        assert notes.shape[-1] <= 32
        return torch.zeros((*notes.shape, 128))


def test_weights_share_one_axis_but_not_pitch_classes() -> None:
    logits = torch.zeros((2, 3, 128))
    weights = torch.ones((3, 128))
    weights[1, 36] = 0
    weights[2, 36] = 0.5
    weighted = masked_logits(logits, weights)
    assert bool(weighted[:, 1, 36].isneginf().all())
    torch.testing.assert_close(weighted[:, 2, 36].exp(), torch.tensor([0.5, 0.5]))


def test_reveal_only_unpinned_notes_in_core() -> None:
    pitches = torch.tensor([[MASK, 45, MASK, MASK]])
    weights = torch.zeros((4, 128))
    weights[:, 40] = 1
    center = torch.tensor([False, True, True, False])
    result = denoise_core(
        UniformPitch(), pitches, weights, center, torch.Generator().manual_seed(1)
    )
    torch.testing.assert_close(result, torch.tensor([[MASK, 45, 40, MASK]]))


def test_windows_preserve_skeleton_and_final_downbeat() -> None:
    skeleton = torch.tensor([[40, 41] * 16 + [42], [43, 44] * 16 + [45]])
    weights = torch.zeros((129, 128))
    weights[:, 39] = 1
    pitches = fill_skeleton(UniformPitch(), skeleton, weights, 32, 2)
    torch.testing.assert_close(pitches[:, ::4], skeleton)
    assert bool((pitches[:, torch.arange(129) % 4 != 0] == 39).all())
