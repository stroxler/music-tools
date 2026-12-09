"""Fill a shared walking-bass skeleton with a frozen mask-diffusion checkpoint."""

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
from .models import MASK, make_model
from .prepare import Chord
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


def masked_logits[Clip: IntVar, Beat: IntVar](
    logits: Tensor[[Clip, Beat, 128]],
    weights: Tensor[[Beat, 128]],
) -> Tensor[[Clip, Beat, 128]]:
    # Adding log weights multiplies pitch probabilities before normalization.
    # A zero weight is a hard prohibition, not merely a small preference.
    return logits + weights.log()


@torch.no_grad()
def denoise_core[Clip: IntVar, Beat: IntVar](
    model: nn.Module,
    notes: Tensor[[Clip, Beat]],
    weights: Tensor[[Beat, 128]],
    writable: Tensor[[Beat]],
    rng: torch.Generator,
) -> Tensor[[Clip, Beat]]:
    """Reveal only writable masks. Other masks are still unknown context."""
    order = torch.rand(notes.shape, generator=rng)
    will_fill = (notes == MASK) & writable
    for step in range(1, 9):
        reveal = will_fill & (order < step / 8)
        if not bool(reveal.any()):
            continue
        proposed = sample_pitches(masked_logits(model(notes), weights), rng)
        notes = torch.where(reveal, proposed, notes)
        will_fill = will_fill & ~reveal
    return notes


@torch.no_grad()
def fill_skeleton(
    model: nn.Module, skeleton: Tensor, weights: Tensor, context: int, seed: int
) -> Tensor:
    """Commit four bars at a time, with overlap for surrounding musical context."""
    length = (skeleton.shape[1] - 1) * 4 + 1
    if (
        context < 16
        or weights.shape != (length, 128)
        or not bool((weights.sum(dim=-1) > 0).all())
    ):
        raise ValueError(
            "Expected at least 16 beats of context and nonempty pitch support at each beat"
        )
    notes = torch.full((skeleton.shape[0], length), MASK)
    notes[:, ::4] = skeleton
    rng = torch.Generator().manual_seed(seed)
    for core_start in range(0, length - 1, 16):
        core_end = min(core_start + 16, length)
        # Use prior fills on the left and already-known downbeats on both sides.
        left = max(0, min(core_start - (context - 16) // 2, length - context))
        right = min(left + context, length)
        positions = torch.arange(left, right)
        writable = (core_start <= positions) & (positions < core_end)
        notes[:, left:right] = denoise_core(
            model, notes[:, left:right], weights[left:right], writable, rng
        )
    torch.testing.assert_close(notes[:, ::4], skeleton)
    if bool((notes == MASK).any()):
        raise RuntimeError("Sampler did not finish the chorus")
    return notes


def pitch_weights(harmony: Harmony, chord_grid: list[Chord], *, guided: bool) -> Tensor:
    if guided:
        return torch.stack(
            [harmony.weights(chord, t % 4) for t, chord in enumerate(chord_grid)]
        )
    return PLAYABLE.float().expand(len(chord_grid), -1)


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
    grid = sounding_chart(chart)
    context = info["context"]
    gpt = make_model("gpt", context)
    gpt.load_state_dict(
        torch.load(args.checkpoint / "gpt.pt", map_location="cpu", weights_only=True)
    )
    decoder = Sampler(gpt, context, harmony, 96)
    initial = decoder.initial(chart, 8, 617)
    skeleton = decoder.skeleton(initial, chart, 618)
    diffusion = make_model("diffusion", context)
    diffusion.load_state_dict(
        torch.load(
            args.checkpoint / "diffusion.pt", map_location="cpu", weights_only=True
        )
    )
    diffusion.eval()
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
        seconds = perf_counter() - started
        torch.testing.assert_close(clips[:, ::4], skeleton)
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
