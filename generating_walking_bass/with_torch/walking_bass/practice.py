"""Beginner bass etudes: hard pitch masks with the same soft-landing decoder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from .backward_audition import sounding_chart
from .models import BOS, make_model
from .prepare import Chord
from .steer import (
    AUTUMN_LEAVES_CHORUS_START,
    Harmony,
    NoteRule,
    PITCHES,
    PLAYABLE,
    PracticeBar,
    Sampler,
    accompaniment,
    chart_excerpt,
    full_bars,
    metrics,
    triad,
)

if TYPE_CHECKING:
    from shape_extensions import IntVar


def steps[Sample: IntVar](
    previous: Tensor[[Sample]], _chord: Chord, _beat: int
) -> Tensor[[Sample, 128]]:
    distance = (PITCHES - previous[:, None]).abs()
    return ((1 <= distance) & (distance <= 2)) | (previous[:, None] == BOS)


def triad_only[Sample: IntVar](
    previous: Tensor[[Sample]], chord: Chord, _beat: int
) -> Tensor[[Sample, 128]]:
    allowed = torch.zeros(12, dtype=torch.bool)
    allowed[triad(chord)] = True
    return allowed[PITCHES % 12].expand(previous.shape[0], -1)


def triad_with_approach[Sample: IntVar](
    previous: Tensor[[Sample]], chord: Chord, beat: int
) -> Tensor[[Sample, 128]]:
    if beat == 3:  # zero-based beat index
        return torch.ones((previous.shape[0], 128), dtype=torch.bool)
    return triad_only(previous, chord, beat)


RULES: dict[str, tuple[str, NoteRule | None]] = {
    "soft": ("Soft landing · unrestricted", None),
    "steps": ("Steps only · semitone or whole tone", steps),
    "triad": ("Triad notes only", triad_only),
    "triad-approach": ("Triad notes · beat 4 free", triad_with_approach),
}


TRIAD = PracticeBar(triad_only)
STEPS = PracticeBar(steps)
CRUNCHY = PracticeBar(triad_with_approach, weight_beat_four=False)
SOFT = PracticeBar()
CYCLE = ("Triad only", "Steps only", "Crunchy triad", "Soft landing")


def strategic_plan(block: int, bars: int) -> tuple[list[PracticeBar], list[str]]:
    if block <= 0:
        raise ValueError("Need a positive block size")
    sequence = (TRIAD, STEPS, CRUNCHY, SOFT)
    regions = [(bar // block) % len(sequence) for bar in range(bars + 1)]
    return [sequence[index] for index in regions], [CYCLE[index] for index in regions]


def validate_clips(
    clips: Tensor,
    chart: list[list[Chord]],
    rule: NoteRule | None = None,
    *,
    plan: list[PracticeBar] | None = None,
) -> None:
    harmony = sounding_chart(chart)
    if clips.shape[1] != len(harmony) or not bool(PLAYABLE[clips].all()):
        raise ValueError("wrong length or unplayable pitch")
    previous = torch.cat((torch.full_like(clips[:, :1], BOS), clips[:, :-1]), dim=1)
    for pos, chord in enumerate(harmony):
        current_rule = plan[pos // 4].rule if plan is not None else rule
        if current_rule is None:
            continue
        passed = current_rule(previous[:, pos], chord, pos % 4).gather(
            1, clips[:, pos : pos + 1]
        )
        if not bool(passed.all()):
            raise ValueError(f"rule violation at quarter-note index {pos}")


def nontriad_on_four(clips: Tensor, chart: list[list[Chord]]) -> float:
    notes = clips[:, 3::4].tolist()
    triads = [triad(bar[3]) for bar in chart[:-1]]
    total = sum(
        p % 12 not in tones
        for row in notes
        for p, tones in zip(row, triads, strict=True)
    )
    return round(100 * total / (len(notes) * len(triads)), 1)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    info = json.loads((args.checkpoint / "metrics.json").read_text())
    scores = full_bars(args.scores)
    harmony = Harmony(
        [bars for tune, bars in scores.items() if tune not in info["held_out_groups"]]
    )
    chart = chart_excerpt(scores["Autumn-Leaves"], AUTUMN_LEAVES_CHORUS_START)
    model = make_model("gpt", info["context"])
    model.load_state_dict(
        torch.load(args.checkpoint / "gpt.pt", weights_only=True, map_location="cpu")
    )
    sampler = Sampler(model, info["context"], harmony, 96)
    bos = torch.full((8, 1), BOS)
    opening = chart[0][0]
    weights = (
        sampler.probabilities(bos)
        * harmony.weights(opening, 0)
        * triad_only(bos[:, 0], opening, 0)
    )
    initial = torch.cat(
        (bos, sampler.draw(weights, torch.Generator().manual_seed(617))), dim=1
    )
    collections = []
    report = dict(
        tune="Autumn Leaves",
        choruses_per_mode=8,
        tempo_bpm=175,
        proposals_per_bar=96,
        models=[],
    )
    for name, (label, rule) in RULES.items():
        start = perf_counter()
        clips, ess = sampler.bridges(
            initial, chart, seed=619, targets=None, harmonic_fills=True, rule=rule
        )
        elapsed = perf_counter() - start
        validate_clips(clips, chart, rule)
        jump = clips.diff(dim=1).abs()
        collections.append(dict(label=label, clips=clips.tolist()))
        row = dict(
            id=name,
            label=label,
            seconds=round(elapsed, 2),
            effective_proposals=round(ess, 1),
            maximum_interval=int(jump.max().item()),
            beat4_nontriad_pct=nontriad_on_four(clips, chart),
            **metrics(clips, chart),
        )
        report["models"].append(row)
        print(json.dumps(row), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    labels = [
        dict(label=c[2], voicing=accompaniment(c), triad=triad(c))
        for c in sounding_chart(chart)
    ]
    (args.output / "sample-data.js").write_text(
        "globalThis.NOODLING_SAMPLES = " + json.dumps(collections) + ";\n"
        "globalThis.NOODLING_CHART = " + json.dumps(labels) + ";\n"
    )


if __name__ == "__main__":
    main()
