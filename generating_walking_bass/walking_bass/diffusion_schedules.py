"""Change when notes are revealed, not what the frozen mask diffuser learned."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from .backward_audition import sounding_chart, style_counts
from .diffusion import sample_pitches
from .diffusion_bridges import denoise_core, masked_logits, pitch_weights
from .models import MASK, make_model
from .steer import (
    AUTUMN_LEAVES_CHORUS_START,
    Harmony,
    PLAYABLE,
    Sampler,
    accompaniment,
    chart_excerpt,
    full_bars,
    metrics,
    triad,
)

if TYPE_CHECKING:
    from shape_extensions import IntVar
    from .register_pitch import RegisterPitch

BODY = 128
LENGTH = BODY + 1


def powers_of_two(length: int) -> list[Tensor]:
    beat = torch.arange(length)
    return [beat % 16 == 0, beat % 16 == 8, beat % 8 == 4, beat % 4 == 2, beat % 2 == 1]


def bar_order(length: int, groups: tuple[tuple[int, ...], ...]) -> list[Tensor]:
    beat = torch.arange(length) % 4
    return [torch.isin(beat, torch.tensor(group)) for group in groups]


def window_logits(model: nn.Module, notes: Tensor) -> Tensor:
    """One common snapshot: notes revealed in parallel cannot see each other's draws."""
    batch, length = notes.shape
    # Reuse a 32-note context, retaining only the middle/core of each window.
    spans = [
        (start, min(16, length - start), max(0, min(start - 8, length - 32)))
        for start in range(0, length, 16)
    ]
    inputs = torch.stack([notes[:, left : left + 32] for _, _, left in spans])
    logits = model(inputs.reshape(-1, inputs.shape[-1])).reshape(
        len(spans), batch, inputs.shape[-1], 128
    )
    return torch.cat(
        [
            logits[i, :, start - left : start - left + size]
            for i, (start, size, left) in enumerate(spans)
        ],
        dim=1,
    )


def register_bias[Clip: IntVar, Beat: IntVar](
    notes: Tensor[[Clip, Beat]],
    prior: RegisterPitch,
) -> Tensor[[Clip, Beat, 128]]:
    # Coarse rounds may not know the adjacent downbeat yet. Use the nearest
    # known downbeat on the left, otherwise the unconditional pitch histogram.
    beat = torch.arange(notes.shape[1])
    known = (beat % 4 == 0) & (notes != MASK)
    last = torch.where(known, beat, -1).cummax(dim=1).values
    previous = torch.cat((torch.full_like(last[:, :1], -1), last[:, :-1]), dim=1)
    pitches = notes.gather(1, previous.clamp_min(0)).clamp_max(127)
    conditional = prior.by_register(pitches.flatten()).reshape(
        notes.shape[0], notes.shape[1], 128
    )
    marginal = prior.marginal / prior.marginal.sum()
    distribution = torch.where((previous >= 0).unsqueeze(-1), conditional, marginal)
    return torch.where((beat % 4 == 0)[None, :, None], distribution.sqrt(), 1.0)


@torch.no_grad()
def reveal(
    model: nn.Module,
    notes: Tensor,
    weights: Tensor,
    schedule: list[Tensor],
    rng: torch.Generator,
    *,
    register: RegisterPitch | None = None,
) -> Tensor:
    for positions in schedule:
        pending = (notes == MASK) & positions
        if not bool(pending.any()):
            continue
        logits = masked_logits(window_logits(model, notes), weights)
        if register is not None:
            logits = logits + register_bias(notes, register).log()
        drawn = sample_pitches(logits, rng)
        notes = torch.where(pending, drawn, notes)
    return notes


def refine_two_bars(
    model: nn.Module, notes: Tensor, weights: Tensor, rng: torch.Generator
) -> Tensor:
    """One blocked-remasking sweep, conditioning each block on the rest of the line."""
    positions = torch.arange(notes.shape[-1])
    for start in range(0, notes.shape[-1] - 1, 8):
        block = (start <= positions) & (positions < start + 8)
        notes = reveal(
            model,
            notes.masked_fill(block, MASK),
            weights,
            [block & stage for stage in powers_of_two(notes.shape[-1])],
            rng,
        )
    return notes  # Keep the original next-chorus downbeat.


def random_noodle(model: nn.Module, batch: int, seed: int) -> Tensor:
    """The original random-reveal baseline, with a range mask added."""
    rng = torch.Generator().manual_seed(seed)
    weights = PLAYABLE.float().expand(32, -1)
    writable = torch.ones(32, dtype=torch.bool)
    notes = denoise_core(model, torch.full((batch, 32), MASK), weights, writable, rng)
    while notes.shape[1] < LENGTH:
        window = torch.cat((notes[:, -16:], torch.full((batch, 16), MASK)), dim=1)
        notes = torch.cat(
            (notes, denoise_core(model, window, weights, writable, rng)[:, 16:]), dim=1
        )
    return notes[:, :LENGTH]


def motion(clips: Tensor) -> dict:
    intervals = clips.diff(dim=-1).abs()
    interior = intervals[:, torch.arange(BODY) % 4 != 3]
    approach = intervals[:, 3::4]

    def fraction(x: Tensor) -> float:
        return round(x.float().mean().item() * 100, 1)

    return dict(
        repeats_pct=fraction(intervals == 0),
        step_pct=fraction((1 <= intervals) & (intervals <= 2)),
        fifth_or_more_inside_bar_pct=fraction(interior >= 7),
        fifth_or_more_into_downbeat_pct=fraction(approach >= 7),
        semitone_into_downbeat_pct=fraction(approach == 1),
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=619)
    args = parser.parse_args()
    torch.set_num_threads(2)
    manifest = json.loads((args.checkpoint / "metrics.json").read_text())
    scores = full_bars(args.scores)
    harmony = Harmony(
        [
            bars
            for tune, bars in scores.items()
            if tune not in manifest["held_out_groups"]
        ]
    )
    chart = chart_excerpt(scores["Autumn-Leaves"], AUTUMN_LEAVES_CHORUS_START)
    grid = sounding_chart(chart)
    gpt = make_model("gpt", 32)
    gpt.load_state_dict(
        torch.load(args.checkpoint / "gpt.pt", map_location="cpu", weights_only=True)
    )
    planner = Sampler(gpt, 32, harmony, 96)
    skeleton = planner.skeleton(planner.initial(chart, 8, 617), chart, 618)
    model = make_model("diffusion", 32)
    model.load_state_dict(
        torch.load(
            args.checkpoint / "diffusion.pt", map_location="cpu", weights_only=True
        )
    )
    model.eval()
    empty = torch.full((8, LENGTH), MASK)
    range_weights = pitch_weights(harmony, grid, guided=False)
    harmonic = pitch_weights(harmony, grid, guided=True)
    hierarchy = powers_of_two(LENGTH)
    center_out = bar_order(LENGTH, ((2,), (1, 3)))
    seed = args.seed
    report: list[dict] = []
    collections = []

    def save(label: str, clips: Tensor, with_chart: bool, started: float) -> None:
        assert clips.shape == empty.shape and bool(PLAYABLE[clips].all())
        collections.append(
            dict(label=label, clips=clips.tolist(), with_chart=with_chart)
        )
        row = dict(
            label=label,
            elapsed_seconds=round(perf_counter() - started, 3),
            **motion(clips),
        )
        if with_chart:
            row.update(metrics(clips, chart), **style_counts(clips, chart))
        report.append(row)
        print(json.dumps(row), flush=True)

    start = perf_counter()
    save("Noodle · original random reveal", random_noodle(model, 8, seed), False, start)
    start = perf_counter()
    buckets = (
        5 * torch.rand(empty.shape, generator=torch.Generator().manual_seed(seed + 10))
    ).long()
    random_schedule = [buckets == i for i in range(5)]
    save(
        "Noodle · random reveal (same windows)",
        reveal(
            model,
            empty,
            range_weights,
            random_schedule,
            torch.Generator().manual_seed(seed),
        ),
        False,
        start,
    )
    start = perf_counter()
    powers = reveal(
        model, empty, range_weights, hierarchy, torch.Generator().manual_seed(seed)
    )
    save("Noodle · powers of two", powers, False, start)
    start = perf_counter()
    save(
        "Noodle · powers of two + 2-bar refinement",
        refine_two_bars(
            model, powers, range_weights, torch.Generator().manual_seed(seed + 1)
        ),
        False,
        start,
    )
    # Hold the downbeats fixed for the within-bar comparison. The random-reveal
    # baseline above uses the old windowing, so it is not an order-only ablation.
    for label, groups in [
        ("2–3–4 together", ((1, 2, 3),)),
        ("2 → 3 → 4", ((1,), (2,), (3,))),
        ("4 → 3 → 2", ((3,), (2,), (1,))),
        ("3 → 2 → 4", ((2,), (1,), (3,))),
    ]:
        start = perf_counter()
        pinned = torch.full_like(empty, MASK)
        pinned[:, ::4] = powers[:, ::4]
        notes = reveal(
            model,
            pinned,
            range_weights,
            bar_order(LENGTH, groups),
            torch.Generator().manual_seed(seed),
        )
        torch.testing.assert_close(notes[:, ::4], powers[:, ::4])
        save("Noodle · " + label, notes, False, start)
    for label, schedule in [
        ("Harmony · downbeats first", hierarchy[:3] + center_out),
        ("Harmony · downbeats last (control)", center_out + hierarchy[:3]),
    ]:
        start = perf_counter()
        save(
            label,
            reveal(
                model,
                empty,
                harmonic,
                schedule,
                torch.Generator().manual_seed(seed),
                register=harmony.register_pitch,
            ),
            True,
            start,
        )
    start = perf_counter()
    pinned = torch.full_like(empty, MASK)
    pinned[:, ::4] = skeleton
    filled = reveal(
        model, pinned, harmonic, center_out, torch.Generator().manual_seed(seed)
    )
    torch.testing.assert_close(filled[:, ::4], skeleton)
    save("Harmony · fixed Markov skeleton, beat 3 first", filled, True, start)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    chords = [dict(label=c[2], voicing=accompaniment(c), triad=triad(c)) for c in grid]
    (args.output / "sample-data.js").write_text(
        "globalThis.NOODLING_SAMPLES = " + json.dumps(collections) + ";\n"
        "globalThis.NOODLING_CHART = " + json.dumps(chords) + ";\n"
    )


if __name__ == "__main__":
    main()
