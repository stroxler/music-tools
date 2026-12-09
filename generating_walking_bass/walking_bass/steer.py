"""Fit pitch marginals and downbeat motion, then steer a frozen pitch GPT."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from time import perf_counter
from typing import TYPE_CHECKING

import jax
from jax import Array, lax, nn, random
from jax import numpy as jnp

from .checkpoint import load_model
from .harmony import (
    HIGH as HIGH,
)
from .harmony import (
    LOW as LOW,
)
from .harmony import (
    PITCHES as PITCHES,
)
from .harmony import (
    PLAYABLE as PLAYABLE,
)
from .harmony import (
    Harmony as Harmony,
)
from .harmony import (
    quality,
)
from .models import BOS, PitchModel
from .prepare import Beat, Chord, score_bytes, score_grid, xml_root
from .probability import finish_mass as finish_mass
from .probability import landing_mass
from .sampling import KeyStream

if TYPE_CHECKING:
    from shape_extensions import IntVar

type NoteRule = Callable[[Array, Chord, int], Array]


@jax.jit
def _draw[Row: IntVar, Choice: IntVar](
    weights: Array[[Row, Choice]], key: Array[[]]
) -> tuple[Array[[Row, 1]], Array[[]]]:
    valid = jnp.all(jnp.isfinite(weights) & (weights >= 0)) & jnp.all(
        jnp.any(weights > 0, axis=-1)
    )
    choice = random.categorical(key, jnp.log(weights), mode="high")
    return choice[:, None], valid


@dataclass(frozen=True)
class PracticeBar:
    rule: NoteRule | None = None
    weight_beat_four: bool = True


def triad(chord: Chord) -> list[int]:
    root, symbol, _ = chord
    q = quality(symbol)
    intervals = (
        [0, 3, 6]
        if q.startswith(("dim", "m7b5"))
        else [0, 3 if q.startswith("m") and not q.startswith("maj") else 4, 7]
    )
    return [(root + i) % 12 for i in intervals]


def accompaniment(chord: Chord) -> list[int]:
    root, symbol, _ = chord
    q = quality(symbol)
    degrees = [60 + pitch_class for pitch_class in triad(chord)]
    if "maj7" in q:
        degrees.append(60 + (root + 11) % 12)
    elif "7" in q:
        degrees.append(60 + (root + 10) % 12)
    elif q == "6":
        degrees.append(60 + (root + 9) % 12)
    return sorted(degrees)


def full_bars(path: Path) -> dict[str, list[list[Beat]]]:
    return {
        PurePosixPath(name).stem: [
            beats if duration == 4 else []
            for duration, beats in score_grid(xml_root(name, data))
        ]
        for name, data in score_bytes(path)
        if PurePosixPath(name).parent.name == "musicxml"
    }


class Sampler:
    def __init__(
        self, model: PitchModel, context: int, harmony: Harmony, candidates: int
    ):
        self.model = model
        self.context = context
        self.harmony = harmony
        self.candidates = candidates

    def _window[Clip: IntVar, Beat: IntVar](
        self, prefix: Array[[Clip, Beat]]
    ) -> tuple[Array[[Clip, int]], int]:
        length = min(prefix.shape[1], self.context)
        return jnp.pad(
            prefix[:, -self.context :],
            ((0, 0), (0, self.context - length)),
            constant_values=BOS,
        ), length

    def probabilities[Clip: IntVar, Beat: IntVar](
        self, prefix: Array[[Clip, Beat]]
    ) -> Array[[Clip, 128]]:
        return self._window_probabilities(*self._window(prefix))

    def _window_probabilities[Clip: IntVar, Beat: IntVar](
        self, window: Array[[Clip, Beat]], length: int
    ) -> Array[[Clip, 128]]:
        # Real tokens still start at position zero. The causal GPT and GRU
        # cannot see BOS right-padding, so the last valid logit is unchanged.
        logits = lax.dynamic_index_in_dim(
            self.model(window), jnp.asarray(length - 1), axis=1, keepdims=False
        )
        return nn.softmax(jnp.where(PLAYABLE, logits, -jnp.inf), axis=-1)

    def _advance[Clip: IntVar, Beat: IntVar](
        self, window: Array[[Clip, Beat]], length: int, pitch: Array[[Clip, 1]]
    ) -> tuple[Array[[Clip, Beat]], int]:
        if length == self.context:
            # At capacity, slide the window and reset the model's positions
            # exactly as with a fresh crop of the committed prefix.
            return jnp.concatenate((window[:, 1:], pitch), axis=1), length
        return lax.dynamic_update_slice_in_dim(
            window, pitch, jnp.asarray(length), axis=1
        ), length + 1

    @staticmethod
    def draw[Row: IntVar, Choice: IntVar](
        weights: Array[[Row, Choice]], key: Array[[]]
    ) -> Array[[Row, 1]]:
        notes, valid = _draw(weights, key)
        # Categorical would otherwise return an index even for all -inf logits.
        if not bool(valid):
            raise ValueError(
                "Cannot draw from invalid or empty pitch/candidate weights"
            )
        return notes

    def initial(
        self,
        chart: list[list[Chord]],
        clips: int,
        seed: int,
        *,
        rule: NoteRule | None = None,
    ) -> Array:
        bos = jnp.full((clips, 1), BOS, dtype=jnp.int32)
        chord = chart[0][0]
        weights = self.probabilities(bos) * self.harmony.weights(chord, 0)
        if rule is not None:
            weights = weights * rule(bos[:, 0], chord, 0)
        return jnp.concatenate((bos, self.draw(weights, random.key(seed))), axis=1)

    def skeleton(
        self,
        initial: Array,
        chart: list[list[Chord]],
        seed: int,
        *,
        register_strength: float = 0.5,
    ) -> Array:
        rng = KeyStream(seed)
        downbeats = [initial[:, -1:]]
        for bar in chart[1:]:
            previous = downbeats[-1][:, 0]
            scores = self.harmony.prior(previous) * self.harmony.weights(bar[0], 0)
            scores = scores * self.register_weights(previous, register_strength)
            downbeats.append(self.draw(scores, rng.next()))
        return jnp.concatenate(downbeats, axis=1)

    def register_weights(self, previous_downbeat: Array, strength: float) -> Array:
        return self.harmony.register_pitch.by_register(previous_downbeat) ** strength

    def sequential(
        self,
        initial: Array,
        chart: list[list[Chord]],
        by_beat: bool | None,
        seed: int,
        *,
        register_strength: float = 0.5,
    ) -> Array:
        rng = KeyStream(seed)
        window, length = self._window(initial)
        notes = [initial[:, -1:]]
        harmony = [chord for bar in chart[:-1] for chord in bar] + [chart[-1][0]]
        for t, chord in enumerate(harmony[1:], 1):
            weights = (
                1
                if by_beat is None
                else self.harmony.weights(chord, t % 4 if by_beat else None)
            )
            if t % 4 == 0 and register_strength:
                weights = weights * self.register_weights(
                    notes[-4][:, 0], register_strength
                )
            pitch = self.draw(
                self._window_probabilities(window, length) * weights, rng.next()
            )
            notes.append(pitch)
            window, length = self._advance(window, length, pitch)
        return jnp.concatenate((initial[:, 1:-1], *notes), axis=1)

    def bridges(
        self,
        initial: Array,
        chart: list[list[Chord]],
        *,
        seed: int,
        targets: Array | None,
        harmonic_fills: bool,
        register_strength: float = 0.5,
        backward_meter: bool = False,
        rule: NoteRule | None = None,
        practice_plan: Sequence[PracticeBar] | None = None,
    ) -> tuple[Array, float]:
        if (rule is not None or practice_plan is not None) and (
            targets is not None or backward_meter
        ):
            raise ValueError(
                "Practice rules currently apply to forward soft landings only"
            )
        if practice_plan is None:
            practice_plan = [PracticeBar(rule)] * len(chart)
        elif rule is not None or len(practice_plan) != len(chart):
            raise ValueError(
                "Supply one rule or a practice plan covering every bar and the final downbeat"
            )
        rng = KeyStream(seed)
        window, length = self._window(initial)
        downbeat = initial[:, -1:]
        notes = [initial[:, 1:]]
        clips = len(initial)
        if targets is not None and targets.shape != (clips, len(chart)):
            raise ValueError("Expected one target per clip and downbeat")
        k = self.candidates
        effective_sizes = []
        for bar, (current, upcoming) in enumerate(zip(chart, chart[1:])):
            current_practice = practice_plan[bar]
            upcoming_rule = practice_plan[bar + 1].rule
            # At the first fill beat, compute the shared distribution only once
            # per clip; the candidates still draw independently from it.
            probabilities = jnp.repeat(
                self._window_probabilities(window, length), k, axis=0
            )
            trials, trial_length = jnp.repeat(window, k, axis=0), length
            previous = jnp.repeat(downbeat, k, axis=0)
            fills = []
            for beat in (1, 2, 3):
                original_beat = 4 - beat if backward_meter else beat
                use_weights = harmonic_fills and (
                    original_beat != 3 or current_practice.weight_beat_four
                )
                weights = (
                    self.harmony.weights(current[beat], original_beat)
                    if use_weights
                    else 1
                )
                proposal = probabilities * weights
                if current_practice.rule is not None:
                    proposal = proposal * current_practice.rule(
                        previous[:, 0], current[beat], original_beat
                    )
                previous = self.draw(proposal, rng.next())
                fills.append(previous)
                trials, trial_length = self._advance(trials, trial_length, previous)
                probabilities = self._window_probabilities(trials, trial_length)
            landing = probabilities
            if upcoming_rule is not None:
                # The next bar owns its downbeat, including at exercise switches.
                # Preserve legal probability mass rather than renormalizing it.
                landing = landing * upcoming_rule(previous[:, 0], upcoming[0], 0)
            target = (
                None
                if targets is None
                else lax.dynamic_slice_in_dim(targets, jnp.asarray(bar + 1), 1, axis=1)
            )
            if target is None:
                weights = self.harmony.weights(upcoming[0], 0)
                landing_weights = weights * self.register_weights(
                    downbeat[:, 0], register_strength
                )
                mass = landing_mass(landing.reshape(clips, k, 128), landing_weights)
            else:
                landing_weights = None
                wanted = jnp.repeat(target, k, axis=0)
                mass = jnp.take_along_axis(landing, wanted, axis=-1).reshape(clips, k)
            effective_sizes.append(
                (mass.sum(axis=1) ** 2 / (mass**2).sum(axis=1)).mean()
            )
            selected = self.draw(mass, rng.next())[:, 0] + jnp.arange(clips) * k
            if target is not None:
                downbeat = target
            else:
                assert landing_weights is not None
                downbeat = self.draw(landing[selected] * landing_weights, rng.next())
            notes.extend(pitch[selected] for pitch in fills)
            notes.append(downbeat)
            window, length = self._advance(trials[selected], trial_length, downbeat)
        # Keep the final landing. Metrics can slice it off; an audition shouldn't.
        return (
            jnp.concatenate(notes, axis=1),
            sum(jnp.stack(effective_sizes).tolist()) / len(effective_sizes),
        )


def metrics(clips: Array, chart: list[list[Chord]]) -> dict:
    totals: defaultdict[str, int] = defaultdict(int)
    for row in clips.tolist():
        for bar, chords in enumerate(chart[:-1]):
            for beat, chord in enumerate(chords):
                index = bar * 4 + beat
                pitch_class = row[index] % 12
                totals["notes"] += 1
                totals["triad"] += pitch_class in triad(chord)
                if beat == 0:
                    totals["downbeats"] += 1
                    totals["roots"] += pitch_class == chord[0]
                    if bar:
                        totals["entries"] += 1
                        totals["step_entries"] += (
                            1 <= abs(row[index] - row[index - 1]) <= 2
                        )
                        totals["large_entries"] += abs(row[index] - row[index - 1]) >= 7
    return {
        key: round(totals[numerator] * 100 / totals[denominator], 1)
        for key, numerator, denominator in [
            ("root_on_1_pct", "roots", "downbeats"),
            ("triad_pct", "triad", "notes"),
            ("step_into_1_pct", "step_entries", "entries"),
            ("fifth_or_larger_into_1_pct", "large_entries", "entries"),
        ]
    }


# The score's first measure is a one-bar intro. The Cm7-led 32-bar form
# starts at measures 2, 34, 66, ... . Indices in score arrays are zero-based.
AUTUMN_LEAVES_CHORUS_START = 1


def chart_excerpt(bars: list[list[Beat]], start: int) -> list[list[Chord]]:
    chart = []
    for i, bar in enumerate(bars[start : start + 33], start + 1):
        chords = [chord for _, chord in bar if chord is not None]
        if len(chords) != 4:
            raise ValueError(f"Not a complete 4/4 chord grid at measure index {i}")
        chart.append(chords)
    if len(chart) != 33:
        raise ValueError("Need 32 bars plus the next downbeat")
    return chart


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tune", default="Autumn-Leaves")
    parser.add_argument(
        "--start",
        type=int,
        help="One-based score measure index; defaults to 2 for Autumn-Leaves",
    )
    parser.add_argument("--candidates", type=int, default=96)
    parser.add_argument("--clips", type=int, default=8)
    parser.add_argument("--seed", type=int, default=617)
    args = parser.parse_args()
    info = json.loads((args.checkpoint / "metrics.json").read_text())
    scores = full_bars(args.scores)
    held_out = set(info["held_out_groups"])
    assert args.tune in held_out, "choose a held-out chart"
    harmony = Harmony([bars for tune, bars in scores.items() if tune not in held_out])
    default_start = AUTUMN_LEAVES_CHORUS_START if args.tune == "Autumn-Leaves" else 0
    start_index = default_start if args.start is None else args.start - 1
    if start_index < 0:
        parser.error("--start must be at least 1")
    chart = chart_excerpt(scores[args.tune], start_index)
    model = load_model(args.checkpoint, "gpt", info["context"])
    sampler = Sampler(model, info["context"], harmony, args.candidates)
    initial = sampler.initial(chart, args.clips, args.seed)
    skeleton = sampler.skeleton(initial, chart, args.seed + 1)
    collections = []
    report = dict(
        tune=args.tune,
        start=start_index + 1,
        terminal_score_measure=start_index + 33,
        seed=args.seed,
        candidates_per_bar=args.candidates,
        fitted_notes=harmony.note_count,
        fitted_downbeat_transitions=harmony.transition_count,
        training_tunes=len(scores) - len(held_out),
        models=[],
    )
    for name, mode in [
        ("Range only", "range"),
        ("Chord only · note by note", "chord"),
        ("Chord + beat · note by note", "beat"),
        ("Soft landing · bar by bar", "soft"),
        ("Fixed skeleton · pure GPT", "pure"),
        ("Fixed skeleton · chord + beat", "guided"),
    ]:
        start = perf_counter()
        if mode in {"range", "chord", "beat"}:
            clips = sampler.sequential(
                initial,
                chart,
                {"range": None, "chord": False, "beat": True}[mode],
                args.seed + 2,
                register_strength=0 if mode == "range" else 0.5,
            )
            ess = None
        else:
            clips, ess = sampler.bridges(
                initial,
                chart,
                seed=args.seed + 2,
                targets=None if mode == "soft" else skeleton,
                harmonic_fills=mode != "pure",
            )
        jax.block_until_ready(clips)
        elapsed = perf_counter() - start
        assert clips.shape == (args.clips, 129) and bool(PLAYABLE[clips].all())
        if mode in {"pure", "guided"}:
            assert bool(jnp.array_equal(clips[:, ::4], skeleton))
        collections.append(dict(label=name, clips=clips.tolist()))
        row = dict(
            label=name,
            seconds=round(elapsed, 2),
            mean_effective_candidates=round(ess, 1) if ess else None,
            **metrics(clips, chart),
        )
        report["models"].append(row)
        print(json.dumps(row), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "sample-data.js").write_text(
        "globalThis.NOODLING_SAMPLES = " + json.dumps(collections) + ";\n"
        "globalThis.NOODLING_CHART = "
        + json.dumps(
            [
                dict(root=c[0], label=c[2], tones=triad(c), voicing=accompaniment(c))
                for c in [c for bar in chart[:-1] for c in bar] + [chart[-1][0]]
            ]
        )
        + ";\n"
    )


if __name__ == "__main__":
    main()
