"""Train and compare four pitch-only generators with JAX on CPU."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
from time import perf_counter
from typing import TYPE_CHECKING, Any, TypedDict

import jax
from jax import Array, numpy as jnp
import numpy as np
import optax

from .augment import transpose_batch
from .checkpoint import save_model
from .diffusion import corrupt, denoise, sample_pitches, training_example
from .models import BOS, MASK, PitchModel, make_model, note_losses, previous_notes
from .sampling import KeyStream
from .validation import score_batch

if TYPE_CHECKING:
    from shape_extensions import Int, IntVar

MODELS = ("mlp", "gru", "gpt", "diffusion")


class Track(TypedDict):
    score: str
    group: str
    runs: list[list[int]]


def split_windows[Beat: IntVar](
    records: list[Track], context: Int[Beat], seed: int
) -> tuple[Array[[Any, Beat]], Array[[Any, Beat]], list[str]]:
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
                # Keep windows on the host while preparing the split. Evaluate each held-out beat at most once.
                stride = context if is_validation else 1
                rows.append(
                    np.lib.stride_tricks.sliding_window_view(run, context)[::stride]
                )
    return (
        jnp.asarray(np.concatenate(train), dtype=jnp.int32),
        jnp.asarray(np.concatenate(validation), dtype=jnp.int32),
        held_out,
    )


def batch_loss[Batch: IntVar, Beat: IntVar](
    model: PitchModel, clean: Array[[Batch, Beat]], *, diffusion: bool, key: Array[[]]
) -> Array[[]]:
    if not diffusion:
        return note_losses(model(previous_notes(clean)), clean).mean()
    noisy, hidden = training_example(clean, key)
    losses = note_losses(model(noisy), clean)
    # No credit for copying visible notes. Empty masks contribute nothing.
    return (losses * hidden).sum() / jnp.maximum(hidden.sum(), 1)


def make_train_step(
    optimizer: optax.GradientTransformation,
    *,
    diffusion: bool,
    transpose: bool,
    batch_size: int,
):
    def loss(model: PitchModel, clean: Array, key: Array[[]]) -> Array[[]]:
        return batch_loss(model, clean, diffusion=diffusion, key=key)

    differentiate = jax.value_and_grad(loss)

    @jax.jit
    def step[Row: IntVar, Beat: IntVar](
        model: PitchModel,
        state: optax.OptState,
        train: Array[[Row, Beat]],
        data_key: Array[[]],
        noise_key: Array[[]],
        shift_key: Array[[]],
    ) -> tuple[PitchModel, optax.OptState, Array[[]], Array[[]]]:
        rows = jax.random.randint(data_key, (batch_size,), 0, train.shape[0])
        clean = train[rows]
        shifted_count = jnp.zeros((), dtype=jnp.int32)
        if transpose:
            clean, shifts = transpose_batch(clean, shift_key)
            shifted_count = (shifts != 0).sum()
        value, gradient = differentiate(model, clean, noise_key)
        # Optax's ArrayTree type doesn't describe registered dataclasses. The
        # AdamW state is per leaf, so pass array leaves and restore the model tree.
        params, tree = jax.tree.flatten(model)
        updates, state = optimizer.update(jax.tree.leaves(gradient), state, params)
        updated = jax.tree.unflatten(
            tree, jax.tree.leaves(optax.apply_updates(params, updates))
        )
        return updated, state, value, shifted_count

    return step


def predict[Batch: IntVar, Beat: IntVar](
    model: PitchModel, tokens: Array[[Batch, Beat]]
) -> Array[[Batch, Beat, 128]]:
    return model(tokens)


def sample_diffusion[Batch: IntVar, Beat: IntVar](
    model: PitchModel, notes: Array[[Batch, Beat]], key: Array[[]]
) -> Array[[Batch, Beat]]:
    return denoise(model, notes, key)


predict_jit = jax.jit(predict)
sample_diffusion_jit = jax.jit(sample_diffusion)


def evaluate(model: PitchModel, windows: Array, *, diffusion: bool) -> float:
    loss_sum, count = 0.0, 0
    rng = KeyStream(4242)
    for start in range(0, windows.shape[0], 64):
        clean = windows[start : start + 64]
        if diffusion:
            noise = jax.random.uniform(rng.next(), clean.shape)
            level = jnp.full((clean.shape[0], 1), 0.5)
            inputs, scored = corrupt(clean, level, noise)
        else:
            inputs = previous_notes(clean)
            scored = jnp.ones_like(clean, dtype=bool)
        nats, notes = score_batch(predict_jit(model, inputs), clean, scored)
        loss_sum += nats
        count += notes
    if count == 0:
        raise ValueError("No held-out notes were scored")
    return loss_sum / count


def sample(
    model: PitchModel, name: str, context: int, seed: int, count: int = 8
) -> Array:
    rng = KeyStream(seed)
    if name == "diffusion":
        return sample_diffusion_jit(model, jnp.full((count, context), MASK), rng.next())
    # Causal models cannot see the padding to their right. Keep the input
    # width fixed to reuse one compiled forward pass for the whole sequence.
    notes = jnp.full((count, context), BOS)
    generated = []
    for beat in range(context):
        new = sample_pitches(
            predict_jit(model, notes)[:, beat : beat + 1, :], rng.next()
        )
        generated.append(new)
        if beat + 1 < context:
            notes = notes.at[:, beat + 1 : beat + 2].set(new)
    return jnp.concatenate(generated, axis=1)


def fit(name: str, args: argparse.Namespace, train: Array, validation: Array) -> dict:
    model = make_model(name, args.context, jax.random.key(args.seed))
    is_diffusion = name == "diffusion"
    optimizer = optax.adamw(args.lr, weight_decay=0.01)
    state = optimizer.init(jax.tree.leaves(model))
    step = make_train_step(
        optimizer,
        diffusion=is_diffusion,
        transpose=args.transpose,
        batch_size=args.batch,
    )
    data_rng = KeyStream(args.seed + 1)
    noise_rng = KeyStream(args.seed + 2)
    shift_rng = KeyStream(args.seed + 4)
    history = []
    shifted_windows = 0
    validation_ce = sample_seconds = None
    train_seconds = recent_loss = first_step_seconds = 0.0
    wall_start = segment_start = perf_counter()
    for step_number in range(1, args.steps + 1):
        model, state, loss, shifted = step(
            model, state, train, data_rng.next(), noise_rng.next(), shift_rng.next()
        )
        # Synchronize device work so the reported CPU time includes computation.
        loss_value = float(loss)
        shifted_windows += int(shifted)
        if not math.isfinite(loss_value):
            raise RuntimeError(f"{name}: non-finite training loss")
        if step_number == 1:
            first_step_seconds = perf_counter() - segment_start
        recent_loss += loss_value
        save_samples = step_number in args.sample_at or step_number == args.steps
        if step_number % args.eval_every != 0 and not save_samples:
            continue
        train_seconds += perf_counter() - segment_start
        recent_steps = step_number - (history[-1]["step"] if history else 0)
        validation_ce = evaluate(model, validation, diffusion=is_diffusion)
        history.append(
            dict(
                step=step_number,
                train_seconds=round(train_seconds, 3),
                train_ce=round(recent_loss / recent_steps, 4),
                validation_ce=round(validation_ce, 4),
            )
        )
        if save_samples:
            start = perf_counter()
            notes = sample(model, name, args.context, args.seed + 3)
            if args.backward:
                notes = notes[:, ::-1]
            rows = notes.tolist()
            sample_seconds = perf_counter() - start
            filename = (
                f"{name}-samples.json"
                if step_number == args.steps
                else f"{name}-step{step_number}-samples.json"
            )
            (args.output / filename).write_text(json.dumps(rows, indent=2) + "\n")
        recent_loss = 0.0
        segment_start = perf_counter()
    if validation_ce is None or sample_seconds is None:
        raise ValueError("no final evaluation; steps must be positive")
    save_model(args.output, name, model)
    row = dict(
        model=name,
        parameters=sum(leaf.size for leaf in jax.tree.leaves(model)),
        history=history,
        train_seconds=round(train_seconds, 3),
        first_step_seconds=round(first_step_seconds, 3),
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
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument(
        "--sample-at", type=int, nargs="*", default=(100, 500, 1000, 2000)
    )
    parser.add_argument(
        "--transpose",
        action="store_true",
        help="Shift training crops by up to five semitones, within E1–D4",
    )
    parser.add_argument(
        "--backward",
        action="store_true",
        help="Train on reversed crops; export samples in playing order",
    )
    args = parser.parse_args()
    if args.backward and "diffusion" in args.models:
        parser.error(
            "--backward is an autoregressive comparison; select causal models with --models"
        )
    if min(args.steps, args.batch, args.eval_every) < 1:
        parser.error("steps, batch, and eval-every must be positive")
    train, validation, groups = split_windows(
        json.loads(args.corpus.read_text()), args.context, args.seed
    )
    if args.backward:
        train, validation = train[:, ::-1], validation[:, ::-1]
    args.output.mkdir(parents=True, exist_ok=True)
    report: dict = dict(
        context=args.context,
        steps=args.steps,
        batch=args.batch,
        seed=args.seed,
        backward=args.backward,
        backend=jax.default_backend(),
        lr=args.lr,
        jax=jax.__version__,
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
