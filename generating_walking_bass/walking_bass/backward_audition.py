"""Run forward and backward checkpoints against identical sounding anchors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
from jax import Array
from jax import numpy as jnp

from .checkpoint import load_model
from .models import BOS
from .prepare import Chord
from .steer import (
    AUTUMN_LEAVES_CHORUS_START,
    Harmony,
    Sampler,
    accompaniment,
    chart_excerpt,
    full_bars,
    metrics,
    triad,
)


def sounding_chart(chart: list[list[Chord]]) -> list[Chord]:
    return [chord for bar in chart[:-1] for chord in bar] + [chart[-1][0]]


def backward_chart(chart: list[list[Chord]]) -> list[list[Chord]]:
    """Regroup the reversed quarter-note timeline without shifting its chords."""
    full = sounding_chart(chart)[::-1]
    return [full[start : start + 4] for start in range(0, len(full), 4)]


def style_counts(clips: Array, chart: list[list[Chord]]) -> dict:
    motion = jnp.diff(clips, axis=1)
    approaches = motion[:, 3::4]  # Includes the sounded next-chorus downbeat.
    chromatic = jnp.abs(approaches) == 1
    triads = [triad(bar[3]) for bar in chart[:-1]]
    color = jnp.asarray(
        [
            [pitch % 12 not in tones for pitch, tones in zip(row, triads, strict=True)]
            for row in clips[:, 3::4].tolist()
        ]
    )
    # Compare both direction and size; none of these is a quality metric.
    runs = jnp.sign(motion.reshape(len(clips), -1, 4))
    turns = (runs[:, :, :-1] * runs[:, :, 1:] < 0).any(axis=-1)

    def pct(mask: Array) -> float:
        return round(float(mask.astype(jnp.float32).mean()) * 100, 1)

    return dict(
        semitone_approach_pct=pct(chromatic),
        ascending_semitone_pct=pct(approaches == 1),
        descending_semitone_pct=pct(approaches == -1),
        nontriad_semitone_pickup_pct=pct(color & chromatic),
        contour_turn_pct=pct(turns),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("forward", type=Path)
    parser.add_argument("backward", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    forward, backward = (
        json.loads((directory / "metrics.json").read_text())
        for directory in (args.forward, args.backward)
    )
    for key in (
        "held_out_groups",
        "steps",
        "context",
        "seed",
        "batch",
        "lr",
        "transpose",
    ):
        if forward[key] != backward[key]:
            raise ValueError(f"Forward and backward runs differ in {key}")
    if forward.get("backward") or not backward.get("backward"):
        raise ValueError("Pass forward weights first, then backward weights")
    scores = full_bars(args.scores)
    harmony = Harmony(
        [
            bars
            for tune, bars in scores.items()
            if tune not in forward["held_out_groups"]
        ]
    )
    chart = chart_excerpt(scores["Autumn-Leaves"], AUTUMN_LEAVES_CHORUS_START)
    context = forward["context"]
    forward_gpt = load_model(args.forward, "gpt", context)
    planner = Sampler(forward_gpt, context, harmony, 96)
    initial = planner.initial(chart, 8, 617)
    skeleton = planner.skeleton(initial, chart, 618)
    audition = []
    report = dict(
        chart="Autumn Leaves",
        score_start_measure=AUTUMN_LEAVES_CHORUS_START + 1,
        terminal_score_measure=AUTUMN_LEAVES_CHORUS_START + 33,
        steps=forward["steps"],
        pitches=context,
        proposals_per_bar=96,
        models=[],
    )
    for name in ("gru", "gpt"):
        for reverse, path, training in (
            (False, args.forward, forward),
            (True, args.backward, backward),
        ):
            model = (
                forward_gpt
                if name == "gpt" and not reverse
                else load_model(path, name, context)
            )
            sampler = Sampler(model, context, harmony, 96)
            oriented_skeleton = jnp.flip(skeleton, axis=1) if reverse else skeleton
            start = jnp.concatenate(
                (
                    jnp.full_like(oriented_skeleton[:, :1], BOS),
                    oriented_skeleton[:, :1],
                ),
                axis=1,
            )
            oriented_chart = backward_chart(chart) if reverse else chart
            begin = perf_counter()
            notes, ess = sampler.bridges(
                start,
                oriented_chart,
                seed=619,
                targets=oriented_skeleton,
                harmonic_fills=True,
                backward_meter=reverse,
            )
            jax.block_until_ready(notes)
            seconds = perf_counter() - begin
            clips = jnp.flip(notes, axis=1) if reverse else notes
            assert bool(jnp.array_equal(clips[:, ::4], skeleton))
            assert clips.shape == (8, 129)
            label = name.upper() + (" · backward" if reverse else " · forward")
            audition.append(dict(label=label, clips=clips.tolist()))
            training_metrics = next(
                row for row in training["models"] if row["model"] == name
            )
            row = dict(
                label=label,
                validation_perplexity=training_metrics["validation_perplexity"],
                training_seconds=training_metrics["train_seconds"],
                generation_seconds=round(seconds, 2),
                effective_proposals=round(ess, 1),
                **metrics(clips, chart),
                **style_counts(clips, chart),
            )
            report["models"].append(row)
            print(json.dumps(row), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    labels = [dict(label=c[2], voicing=accompaniment(c)) for c in sounding_chart(chart)]
    (args.output / "sample-data.js").write_text(
        "globalThis.NOODLING_SAMPLES = " + json.dumps(audition) + ";\n"
        "globalThis.NOODLING_CHART = " + json.dumps(labels) + ";\n"
    )


if __name__ == "__main__":
    main()
