"""Audition unweighted beat fours and cycling practice blocks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

from .backward_audition import sounding_chart
from .models import BOS, make_model
from .practice import (
    CRUNCHY,
    strategic_plan,
    triad_only,
    triad_with_approach,
    validate_clips,
)
from .prepare import Chord
from .steer import (
    AUTUMN_LEAVES_CHORUS_START,
    Harmony,
    PracticeBar,
    Sampler,
    accompaniment,
    chart_excerpt,
    full_bars,
    triad,
)


def approach_rates(
    clips: Tensor, chart: list[list[Chord]], bar_indices: list[int]
) -> dict:
    n = len(bar_indices) * clips.shape[0]
    outside = by_step = by_semitone = 0
    for clip in clips.tolist():
        for i in bar_indices:
            j = i * 4 + 3
            distance = abs(clip[j + 1] - clip[j])
            if clip[j] % 12 not in triad(chart[i][3]):
                outside += 1
                by_step += 1 <= distance <= 2
                by_semitone += distance == 1
    return dict(
        beat_fours=n,
        nontriad_pct=round(100 * outside / n, 1),
        nontriad_into_downbeat_by_step_pct=round(100 * by_step / n, 1),
        nontriad_into_downbeat_by_semitone_pct=round(100 * by_semitone / n, 1),
    )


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
    weighted = PracticeBar(triad_with_approach)
    bars = len(chart) - 1
    experiments = [
        (
            "Free beat 4 · with chord weights (baseline)",
            [weighted] * len(chart),
            ["Free beat 4"] * len(chart),
        ),
        (
            "Crunchy triad · no beat-4 chord weights",
            [CRUNCHY] * len(chart),
            ["Crunchy triad"] * len(chart),
        ),
    ]
    for block in (2, 4):
        plan, names = strategic_plan(block, bars)
        experiments.append((f"Strategic practice · {block}-bar blocks", plan, names))
    collections = []
    report = dict(tune="Autumn Leaves", tempo_bpm=175, clips_per_setting=8, models=[])
    for label, plan, names in experiments:
        start = perf_counter()
        clips, ess = sampler.bridges(
            initial,
            chart,
            seed=619,
            targets=None,
            harmonic_fills=True,
            practice_plan=plan,
        )
        elapsed = perf_counter() - start
        validate_clips(clips, chart, plan=plan)
        collections.append(dict(label=label, clips=clips.tolist(), practice=names))
        indices = [
            i
            for i, setting in enumerate(plan[:-1])
            if setting == CRUNCHY or setting == weighted
        ]
        row = dict(
            label=label,
            seconds=round(elapsed, 2),
            effective_proposals=round(ess, 1),
            **approach_rates(clips, chart, indices),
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
