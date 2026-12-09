"""Train and compare four context-free pitch generators on CPU."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, TypedDict

import torch
from torch import Tensor, nn

from .augment import transpose_batch
from .diffusion import corrupt, denoise, sample_pitches, training_example
from .models import BOS, MASK, make_model, note_losses, previous_notes
from .validation import score_batch

if TYPE_CHECKING:
    from shape_extensions import Int, IntVar

MODELS = ("mlp", "gru", "gpt", "diffusion")


class Track(TypedDict):
    score: str
    group: str
    runs: list[list[int]]


def split_windows[Beat: IntVar](
    records: list[Track],
    context: Int[Beat],
    seed: int,
) -> tuple[Tensor[[Any, Beat]], Tensor[[Any, Beat]], list[str]]:
    groups = sorted(
        {r["group"] for r in records if any(len(run) >= context for run in r["runs"])}
    )
    if len(groups) < 3:
        raise ValueError("Need at least three tune groups with sufficiently long runs")
    random.Random(seed).shuffle(groups)
    held_out = sorted(groups[: max(1, round(len(groups) * 0.2))])
    train, validation = [], []
    for track in records:
        is_validation = track["group"] in held_out
        rows = validation if is_validation else train
        for run in track["runs"]:
            if len(run) >= context:
                # Train on overlapping crops starting at any beat; score each held-out beat at most once.
                rows.append(
                    torch.tensor(run).unfold(
                        0, context, context if is_validation else 1
                    )
                )
    return torch.cat(train), torch.cat(validation), held_out


def batch_loss[Batch: IntVar, Beat: IntVar](
    model: nn.Module,
    clean: Tensor[[Batch, Beat]],
    *,
    diffusion: bool,
    rng: torch.Generator,
) -> Tensor[[]]:
    if not diffusion:
        return note_losses(model(previous_notes(clean)), clean).mean()
    noisy, hidden = training_example(clean, rng)
    losses = note_losses(model(noisy), clean)
    # No credit for copying the visible notes. Empty masks contribute nothing.
    return (losses * hidden).sum() / hidden.sum().clamp_min(1)


@torch.no_grad()
def evaluate(model: nn.Module, windows: Tensor, *, diffusion: bool) -> float:
    model.eval()
    loss_sum, count = 0.0, 0
    rng = torch.Generator().manual_seed(4242)
    for clean in windows.split(64):
        if diffusion:
            noise = torch.rand(clean.shape, generator=rng)
            level = torch.full((clean.shape[0], 1), 0.5)
            noisy, hidden = corrupt(clean, level, noise)
            logits, scored = model(noisy), hidden
        else:
            logits, scored = (
                model(previous_notes(clean)),
                torch.ones_like(clean, dtype=torch.bool),
            )
        nats, notes = score_batch(logits, clean, scored)
        loss_sum += nats
        count += notes
    if count == 0:
        raise ValueError("No held-out notes were scored")
    return loss_sum / count


@torch.no_grad()
def sample(
    model: nn.Module, name: str, context: int, seed: int, count: int = 8
) -> Tensor:
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    if name == "diffusion":
        return denoise(model, torch.full((count, context), MASK), rng)
    notes = torch.full((count, 1), BOS)
    for _ in range(context):
        # One pitch sampled from the newest prediction for each sequence.
        new = sample_pitches(model(notes)[:, -1:, :], rng)
        notes = torch.cat((notes, new), dim=1)
    return notes[:, 1:]


def fit(name: str, args: argparse.Namespace, train: Tensor, validation: Tensor) -> dict:
    torch.manual_seed(args.seed)
    model = make_model(name, args.context)
    is_diffusion = name == "diffusion"
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    data_rng = torch.Generator().manual_seed(args.seed + 1)
    noise_rng = torch.Generator().manual_seed(args.seed + 2)
    shift_rng = torch.Generator().manual_seed(args.seed + 4)
    history = []
    shifted_windows = 0
    validation_ce = sample_seconds = None
    train_seconds = recent_loss = 0.0
    wall_start = segment_start = perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        rows = torch.randint(train.shape[0], (args.batch,), generator=data_rng)
        clean = train[rows]
        if args.transpose:
            clean, shifts = transpose_batch(clean, shift_rng)
            shifted_windows += int((shifts != 0).sum().item())
        loss = batch_loss(model, clean, diffusion=is_diffusion, rng=noise_rng)
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise RuntimeError(f"{name}: non-finite training loss")
        recent_loss += loss_value
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        save_samples = step in args.sample_at or step == args.steps
        if step % args.eval_every != 0 and not save_samples:
            continue
        train_seconds += perf_counter() - segment_start
        recent_steps = step - (history[-1]["step"] if history else 0)
        validation_ce = evaluate(model, validation, diffusion=is_diffusion)
        point = dict(
            step=step,
            train_seconds=round(train_seconds, 3),
            train_ce=round(recent_loss / recent_steps, 4),
            validation_ce=round(validation_ce, 4),
        )
        history.append(point)
        if save_samples:
            start = perf_counter()
            notes = sample(model, name, args.context, args.seed + 3)
            if args.backward:
                notes = notes.flip((1,))
            sample_seconds = perf_counter() - start
            filename = (
                f"{name}-samples.json"
                if step == args.steps
                else f"{name}-step{step}-samples.json"
            )
            (args.output / filename).write_text(
                json.dumps(notes.tolist(), indent=2) + "\n"
            )
        recent_loss = 0.0
        model.train()
        segment_start = perf_counter()
    if validation_ce is None or sample_seconds is None:
        raise ValueError("no final evaluation; steps must be positive")
    torch.save(model.state_dict(), args.output / f"{name}.pt")
    row = dict(
        model=name,
        parameters=sum(p.numel() for p in model.parameters()),
        history=history,
        train_seconds=round(train_seconds, 3),
        wall_seconds=round(perf_counter() - wall_start, 3),
        sample_seconds_for_8=round(sample_seconds, 3),
        shifted_window_pct=round(100 * shifted_windows / (args.steps * args.batch), 2),
        validation_ce=round(validation_ce, 4),
        validation_perplexity=round(math.exp(validation_ce), 4),
        objective="50% masked-note recovery" if is_diffusion else "causal next-pitch",
    )
    print(json.dumps({k: v for k, v in row.items() if k != "history"}), flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--context", type=int, default=16, choices=(16, 32))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument(
        "--sample-at", type=int, nargs="*", default=(100, 500, 1000, 2000)
    )
    parser.add_argument(
        "--transpose",
        action="store_true",
        help="Augment training only: shift whole crops by up to five semitones, within E1–D4",
    )
    parser.add_argument(
        "--backward",
        action="store_true",
        help="Train causal models on reversed crops; export samples in playing order",
    )
    args = parser.parse_args()
    if args.backward and "diffusion" in args.models:
        parser.error(
            "--backward is an autoregressive comparison; select causal models with --models"
        )
    if min(args.steps, args.batch, args.threads, args.eval_every) < 1:
        parser.error("steps, batch, threads, and eval-every must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    train, validation, groups = split_windows(
        json.loads(args.corpus.read_text()), args.context, args.seed
    )
    if args.backward:
        train, validation = train.flip((1,)), validation.flip((1,))
    args.output.mkdir(parents=True, exist_ok=True)
    report: dict = dict(
        context=args.context,
        steps=args.steps,
        batch=args.batch,
        seed=args.seed,
        backward=args.backward,
        threads=args.threads,
        lr=args.lr,
        torch=torch.__version__,
        transpose=args.transpose,
        eval_every=args.eval_every,
        sample_at=args.sample_at,
        train_windows=train.shape[0],
        validation_windows=validation.shape[0],
        held_out_groups=groups,
        models=[],
    )
    print(json.dumps(report), flush=True)
    for name in args.models:
        report["models"].append(fit(name, args, train, validation))
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
