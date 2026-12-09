import torch

from walking_bass.backward_audition import backward_chart, sounding_chart
from walking_bass.models import BOS
from walking_bass.steer import Harmony, Sampler


class UniformPitch(torch.nn.Module):
    def forward(self, prefix: torch.Tensor) -> torch.Tensor:
        return torch.zeros((*prefix.shape, 128))


def test_backward_chart_preserves_each_beats_chord() -> None:
    a, b, c = (0, "7", "C7"), (2, "m7", "Dm7"), (7, "7", "G7")
    forward = [[a, a, a, b], [b, b, c, c], [a] * 4]
    backward = backward_chart(forward)
    assert backward == [[a, c, c, b], [b, b, a, a], [a]]
    assert sounding_chart(backward) == sounding_chart(forward)[::-1]


def test_bridges_keep_terminal_anchor_in_both_directions() -> None:
    chord = (0, "7", "C7")
    chart = [[chord] * 4 for _ in range(3)]
    sampler = Sampler(UniformPitch(), 16, Harmony([]), 4)
    skeleton = torch.tensor([[36, 43, 48]])
    for backward in (False, True):
        oriented = skeleton.flip((1,)) if backward else skeleton
        start = torch.cat((torch.tensor([[BOS]]), oriented[:, :1]), dim=1)
        result, _ = sampler.bridges(
            start,
            backward_chart(chart) if backward else chart,
            seed=1,
            targets=oriented,
            harmonic_fills=True,
            backward_meter=backward,
        )
        sounding = result.flip((1,)) if backward else result
        assert sounding.shape == (1, 9)
        torch.testing.assert_close(sounding[:, ::4], skeleton)
