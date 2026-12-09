"""Change when notes are revealed, not what the frozen mask diffuser learned."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import jax
from jax import Array, lax, random
from jax import numpy as jnp

from .backward_audition import sounding_chart, style_counts
from .checkpoint import load_model
from .diffusion import sample_pitches
from .diffusion_bridges import denoise_core, masked_logits, pitch_weights
from .models import MASK, PitchModel
from .sampling import KeyStream
from .steer import (
    AUTUMN_LEAVES_CHORUS_START,
    PLAYABLE,
    Harmony,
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


def powers_of_two(length: int) -> list[Array]:
    beat = jnp.arange(length)
    return [beat % 16 == 0, beat % 16 == 8, beat % 8 == 4, beat % 4 == 2, beat % 2 == 1]


def bar_order(length: int, groups: tuple[tuple[int, ...], ...]) -> list[Array]:
    beat = jnp.arange(length) % 4
    return [jnp.isin(beat, jnp.asarray(group)) for group in groups]


def window_logits[Clip: IntVar, Beat: IntVar](
    model: PitchModel, notes: Array[[Clip, Beat]]
) -> Array[[Clip, Beat, 128]]:
    """One common snapshot: notes revealed in parallel cannot see each other's draws."""
    batch, length = notes.shape
    # Reuse a 32-note context, retaining only the middle/core of each window.
    spans = [
        (start, min(16, length - start), max(0, min(start - 8, length - 32)))
        for start in range(0, length, 16)
    ]
    inputs = jnp.stack([notes[:, left : left + 32] for _, _, left in spans])
    logits = model(inputs.reshape(-1, inputs.shape[-1])).reshape(
        len(spans), batch, inputs.shape[-1], 128
    )
    return jnp.concatenate(
        [
            logits[i, :, start - left : start - left + size]
            for i, (start, size, left) in enumerate(spans)
        ],
        axis=1,
    )


def register_bias[Clip: IntVar, Beat: IntVar](
    notes: Array[[Clip, Beat]],
    prior: RegisterPitch,
) -> Array[[Clip, Beat, 128]]:
    # Coarse rounds may not know the adjacent downbeat yet. Use the nearest
    # known downbeat on the left, otherwise the unconditional pitch histogram.
    beat = jnp.arange(notes.shape[1])
    known = (beat % 4 == 0) & (notes != MASK)
    last = lax.cummax(jnp.where(known, beat, -1), axis=1)
    previous = jnp.concatenate((jnp.full_like(last[:, :1], -1), last[:, :-1]), axis=1)
    pitches = jnp.minimum(
        jnp.take_along_axis(notes, jnp.maximum(previous, 0), axis=1), 127
    )
    conditional = prior.by_register(pitches.flatten()).reshape(
        notes.shape[0], notes.shape[1], 128
    )
    marginal = prior.marginal / prior.marginal.sum()
    distribution = jnp.where((previous >= 0)[..., None], conditional, marginal)
    return jnp.where((beat % 4 == 0)[None, :, None], jnp.sqrt(distribution), 1.0)


def reveal[E: IntVar, T: IntVar](
    model: PitchModel,
    notes: Array[[E, T]],
    weights: Array[[T, 128]],
    schedule: list[Array],
    rng: KeyStream,
    *,
    register: RegisterPitch | None = None,
) -> Array[[E, T]]:
    for positions in schedule:
        pending = (notes == MASK) & positions
        if not bool(pending.any()):
            continue
        logits = masked_logits(window_logits(model, notes), weights)
        if register is not None:
            logits = logits + jnp.log(register_bias(notes, register))
        drawn = sample_pitches(logits, rng.next())
        notes = jnp.where(pending, drawn, notes)
    return notes


def refine_two_bars(
    model: PitchModel, notes: Array, weights: Array, rng: KeyStream
) -> Array:
    """One blocked-remasking sweep, conditioning each block on the rest of the line."""
    positions = jnp.arange(notes.shape[-1])
    hierarchy = powers_of_two(notes.shape[-1])
    for start in range(0, notes.shape[-1] - 1, 8):
        end = min(start + 8, notes.shape[-1] - 1)
        block = (start <= positions) & (positions < end)
        notes = reveal(
            model,
            jnp.where(block, MASK, notes),
            weights,
            [block & stage for stage in hierarchy],
            rng,
        )
    return notes  # Keep the original next-chorus downbeat.


def random_noodle(model: PitchModel, batch: int, seed: int) -> Array:
    """The original random-reveal baseline, with a range mask added."""
    rng = KeyStream(seed)
    weights = jnp.broadcast_to(PLAYABLE.astype(jnp.float32), (32, 128))
    writable = jnp.ones(32, dtype=jnp.bool_)
    empty = jnp.full((batch, 32), MASK, dtype=jnp.int32)
    notes: list[Array] = [denoise_core(model, empty, weights, writable, rng)]
    for _ in range(32, LENGTH, 16):
        window = jnp.concatenate((notes[-1][:, -16:], empty[:, :16]), axis=1)
        notes.append(denoise_core(model, window, weights, writable, rng)[:, 16:])
    return jnp.concatenate(notes, axis=1)[:, :LENGTH]


def motion(clips: Array) -> dict:
    intervals = jnp.abs(jnp.diff(clips, axis=-1))
    interior = intervals[:, jnp.arange(BODY) % 4 != 3]
    approach = intervals[:, 3::4]

    def fraction(x: Array) -> float:
        return round(float(x.astype(jnp.float32).mean()) * 100, 1)

    return dict(
        repeats_pct=fraction(intervals == 0),
        step_pct=fraction((1 <= intervals) & (intervals <= 2)),
        fifth_or_more_inside_bar_pct=fraction(interior >= 7),
        fifth_or_more_into_downbeat_pct=fraction(approach >= 7),
        semitone_into_downbeat_pct=fraction(approach == 1),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=619)
    args = parser.parse_args()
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
    gpt = load_model(args.checkpoint, "gpt", 32)
    planner = Sampler(gpt, 32, harmony, 96)
    skeleton = planner.skeleton(planner.initial(chart, 8, 617), chart, 618)
    model = load_model(args.checkpoint, "diffusion", 32)
    empty = jnp.full((8, LENGTH), MASK, dtype=jnp.int32)
    range_weights = pitch_weights(harmony, grid, guided=False)
    harmonic = pitch_weights(harmony, grid, guided=True)
    hierarchy = powers_of_two(LENGTH)
    center_out = bar_order(LENGTH, ((2,), (1, 3)))
    seed = args.seed
    report: list[dict] = []
    collections = []

    def save(label: str, clips: Array, with_chart: bool, started: float) -> None:
        jax.block_until_ready(clips)
        elapsed = perf_counter() - started
        assert clips.shape == empty.shape and bool(PLAYABLE[clips].all())
        collections.append(
            dict(label=label, clips=clips.tolist(), with_chart=with_chart)
        )
        row = dict(
            label=label,
            elapsed_seconds=round(elapsed, 3),
            **motion(clips),
        )
        if with_chart:
            row.update(metrics(clips, chart), **style_counts(clips, chart))
        report.append(row)
        print(json.dumps(row), flush=True)

    start = perf_counter()
    save("Noodle · original random reveal", random_noodle(model, 8, seed), False, start)
    start = perf_counter()
    buckets = (5 * random.uniform(random.key(seed + 10), empty.shape)).astype(jnp.int32)
    random_schedule = [buckets == i for i in range(5)]
    save(
        "Noodle · random reveal (same windows)",
        reveal(
            model,
            empty,
            range_weights,
            random_schedule,
            KeyStream(seed),
        ),
        False,
        start,
    )
    start = perf_counter()
    powers = reveal(model, empty, range_weights, hierarchy, KeyStream(seed))
    save("Noodle · powers of two", powers, False, start)
    start = perf_counter()
    save(
        "Noodle · powers of two + 2-bar refinement",
        refine_two_bars(model, powers, range_weights, KeyStream(seed + 1)),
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
        pinned = jnp.full_like(empty, MASK).at[:, ::4].set(powers[:, ::4])
        notes = reveal(
            model, pinned, range_weights, bar_order(LENGTH, groups), KeyStream(seed)
        )
        assert bool(jnp.array_equal(notes[:, ::4], powers[:, ::4]))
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
                KeyStream(seed),
                register=harmony.register_pitch,
            ),
            True,
            start,
        )
    start = perf_counter()
    pinned = jnp.full_like(empty, MASK).at[:, ::4].set(skeleton)
    filled = reveal(model, pinned, harmonic, center_out, KeyStream(seed))
    assert bool(jnp.array_equal(filled[:, ::4], skeleton))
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
