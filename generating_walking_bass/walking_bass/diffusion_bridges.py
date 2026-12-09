"""Fill a shared walking-bass skeleton with a frozen mask-diffusion checkpoint."""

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
from .models import MASK, PitchModel
from .prepare import Chord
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


def masked_logits[Clip: IntVar, Beat: IntVar](
    logits: Array[[Clip, Beat, 128]],
    weights: Array[[Beat, 128]],
) -> Array[[Clip, Beat, 128]]:
    # Adding log weights multiplies pitch probabilities before normalization.
    # A zero weight is a hard prohibition, not merely a small preference.
    return logits + jnp.log(weights)


def denoise_core[Clip: IntVar, Beat: IntVar](
    model: PitchModel,
    notes: Array[[Clip, Beat]],
    weights: Array[[Beat, 128]],
    writable: Array[[Beat]],
    rng: KeyStream,
) -> Array[[Clip, Beat]]:
    """Reveal only writable masks. Other masks are still unknown context."""
    order = random.uniform(rng.next(), notes.shape)
    will_fill = (notes == MASK) & writable
    for step in range(1, 9):
        reveal = will_fill & (order < step / 8)
        if not bool(reveal.any()):
            continue
        proposed = sample_pitches(masked_logits(model(notes), weights), rng.next())
        notes = jnp.where(reveal, proposed, notes)
        will_fill = will_fill & ~reveal
    return notes


def fill_skeleton(
    model: PitchModel, skeleton: Array, weights: Array, context: int, seed: int
) -> Array:
    """Commit four bars at a time, with overlap for surrounding musical context."""
    length = (skeleton.shape[1] - 1) * 4 + 1
    if (
        context < 16
        or weights.shape != (length, 128)
        or not bool((weights.sum(axis=-1) > 0).all())
    ):
        raise ValueError(
            "Expected at least 16 beats of context and nonempty pitch support at each beat"
        )
    notes = (
        jnp.full((skeleton.shape[0], length), MASK, dtype=skeleton.dtype)
        .at[:, ::4]
        .set(skeleton)
    )
    rng = KeyStream(seed)
    width = min(context, length)
    for core_start in range(0, length - 1, 16):
        core_end = min(core_start + 16, length)
        # Use prior fills on the left and already-known downbeats on both sides.
        left = jnp.asarray(
            max(0, min(core_start - (context - 16) // 2, length - context))
        )
        positions = jnp.arange(width) + left
        writable = (core_start <= positions) & (positions < core_end)
        filled = denoise_core(
            model,
            lax.dynamic_slice_in_dim(notes, left, width, axis=1),
            lax.dynamic_slice_in_dim(weights, left, width, axis=0),
            writable,
            rng,
        )
        notes = lax.dynamic_update_slice_in_dim(notes, filled, left, axis=1)
    assert bool(jnp.array_equal(notes[:, ::4], skeleton))
    if bool((notes == MASK).any()):
        raise RuntimeError("Sampler did not finish the chorus")
    return notes


def pitch_weights(harmony: Harmony, chord_grid: list[Chord], *, guided: bool) -> Array:
    if guided:
        return jnp.stack(
            [harmony.weights(chord, t % 4) for t, chord in enumerate(chord_grid)]
        )
    return jnp.broadcast_to(PLAYABLE.astype(jnp.float32), (len(chord_grid), 128))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    info = json.loads((args.checkpoint / "metrics.json").read_text())
    scores = full_bars(args.scores)
    harmony = Harmony(
        [bars for tune, bars in scores.items() if tune not in info["held_out_groups"]]
    )
    chart = chart_excerpt(scores["Autumn-Leaves"], AUTUMN_LEAVES_CHORUS_START)
    grid = sounding_chart(chart)
    context = info["context"]
    gpt = load_model(args.checkpoint, "gpt", context)
    decoder = Sampler(gpt, context, harmony, 96)
    initial = decoder.initial(chart, 8, 617)
    skeleton = decoder.skeleton(initial, chart, 618)
    diffusion = load_model(args.checkpoint, "diffusion", context)
    samples = []
    report = dict(tune="Autumn Leaves", clips_per_setting=8, context=context, models=[])
    methods = [
        ("Diffusion · playable range only", False),
        ("Diffusion · chord + beat", True),
        ("Forward GPT · chord + beat", None),
    ]
    for label, guided in methods:
        started = perf_counter()
        if guided is None:
            clips, _ = decoder.bridges(
                initial, chart, seed=619, targets=skeleton, harmonic_fills=True
            )
        else:
            clips = fill_skeleton(
                diffusion,
                skeleton,
                pitch_weights(harmony, grid, guided=guided),
                context,
                619,
            )
        jax.block_until_ready(clips)
        seconds = perf_counter() - started
        assert bool(jnp.array_equal(clips[:, ::4], skeleton))
        assert clips.shape == (8, 129) and bool(PLAYABLE[clips].all())
        samples.append(dict(label=label, clips=clips.tolist()))
        row = dict(
            label=label,
            seconds=round(seconds, 3),
            **metrics(clips, chart),
            **style_counts(clips, chart),
        )
        report["models"].append(row)
        print(json.dumps(row), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    labels = [dict(label=c[2], voicing=accompaniment(c), triad=triad(c)) for c in grid]
    (args.output / "sample-data.js").write_text(
        "globalThis.NOODLING_SAMPLES = " + json.dumps(samples) + ";\n"
        "globalThis.NOODLING_CHART = " + json.dumps(labels) + ";\n"
    )


if __name__ == "__main__":
    main()
