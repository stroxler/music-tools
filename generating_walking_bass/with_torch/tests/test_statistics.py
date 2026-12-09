import random

import pytest
import torch

from walking_bass.pitch_statistics import (
    count_degrees,
    degree_marginals,
    scores_to_pitches,
)
from walking_bass.probability import backward_message, landing_mass


def test_scatter_bins_match_scalar_loop() -> None:
    rng = random.Random(127)
    data = [(rng.randrange(3), rng.randrange(4), rng.randrange(12)) for _ in range(73)]
    quality, beat, degree = torch.tensor(data).unbind(1)
    reference = torch.zeros(3, 4, 12)
    for q, b, d in data:
        reference[q, b, d] += 1
    counts = count_degrees(quality, beat, degree, 3)
    torch.testing.assert_close(counts, reference)
    blind, aware, global_prior = degree_marginals(counts)
    torch.testing.assert_close(blind.sum(-1), torch.ones(3))
    torch.testing.assert_close(aware.sum(-1), torch.ones(3, 4))
    torch.testing.assert_close(global_prior.sum(), torch.tensor(1.0))


def test_pitch_classes_rotated_not_octaves() -> None:
    on_root = torch.zeros(12)
    on_root[0] = 1
    assert torch.where(scores_to_pitches(on_root, 5))[0].tolist() == list(
        range(5, 128, 12)
    )


@pytest.mark.parametrize("clips,candidates", [(2, 3), (3, 3), (1, 7)])
def test_landing_weights_remain_with_their_clip(clips: int, candidates: int) -> None:
    rng = torch.Generator().manual_seed(7)
    proposal = torch.rand(clips, candidates, 128, generator=rng).softmax(-1)
    weights = torch.rand(clips, 128, generator=rng)
    actual = landing_mass(proposal, weights)
    expected = [
        [sum(float(p * v) for p, v in zip(row, w, strict=True)) for row in sample]
        for sample, w in zip(proposal, weights, strict=True)
    ]
    torch.testing.assert_close(actual, torch.tensor(expected))


def test_markov_message_uses_transition_rows_not_columns() -> None:
    p = torch.tensor([[0.1, 0.9], [0.6, 0.4]])
    torch.testing.assert_close(
        backward_message(p, torch.tensor([0.0, 1.0])), torch.tensor([0.9, 0.4])
    )
