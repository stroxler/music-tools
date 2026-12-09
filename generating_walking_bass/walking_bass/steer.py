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

import torch
from torch import Tensor, nn

from .models import BOS, make_model
from .prepare import Beat, Chord, score_bytes, score_grid, xml_root
from .harmony import (
    HIGH as HIGH,
    LOW as LOW,
    PITCHES as PITCHES,
    PLAYABLE as PLAYABLE,
    Harmony as Harmony,
    quality,
)
from .probability import finish_mass as finish_mass, landing_mass

if TYPE_CHECKING:
    from shape_extensions import IntVar

type NoteRule = Callable[[Tensor, Chord, int], Tensor]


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
        self, model: nn.Module, context: int, harmony: Harmony, candidates: int
    ):
        self.model = model.eval()
        self.context = context
        self.harmony = harmony
        self.candidates = candidates

    def probabilities[Clip: IntVar, Beat: IntVar](
        self, prefix: Tensor[[Clip, Beat]]
    ) -> Tensor[[Clip, 128]]:
        logits = self.model(prefix[:, -self.context :])[:, -1]
        return logits.masked_fill(~PLAYABLE, -torch.inf).softmax(dim=-1)

    @staticmethod
    def draw[Row: IntVar, Choice: IntVar](
        weights: Tensor[[Row, Choice]], rng: torch.Generator
    ) -> Tensor[[Row, 1]]:
        return torch.multinomial(weights, 1, generator=rng)

    def initial(self, chart: list[list[Chord]], clips: int, seed: int) -> Tensor:
        rng = torch.Generator().manual_seed(seed)
        bos = torch.full((clips, 1), BOS)
        note = self.draw(
            self.probabilities(bos) * self.harmony.weights(chart[0][0], 0), rng
        )
        return torch.cat((bos, note), dim=1)

    def skeleton(
        self,
        initial: Tensor,
        chart: list[list[Chord]],
        seed: int,
        *,
        register_strength: float = 0.5,
    ) -> Tensor:
        rng = torch.Generator().manual_seed(seed)
        downbeats = [initial[:, -1:]]
        for bar in chart[1:]:
            previous = downbeats[-1][:, 0]
            scores = self.harmony.prior(previous) * self.harmony.weights(bar[0], 0)
            scores = scores * self.harmony.register_pitch.by_register(previous).pow(
                register_strength
            )
            downbeats.append(self.draw(scores, rng))
        return torch.cat(downbeats, dim=1)

    def register_weights(self, previous_downbeat: Tensor, strength: float) -> Tensor:
        return self.harmony.register_pitch.by_register(previous_downbeat).pow(strength)

    def sequential(
        self,
        initial: Tensor,
        chart: list[list[Chord]],
        by_beat: bool | None,
        seed: int,
        *,
        register_strength: float = 0.5,
    ) -> Tensor:
        rng = torch.Generator().manual_seed(seed)
        prefix = initial
        harmony = [chord for bar in chart[:-1] for chord in bar] + [chart[-1][0]]
        for t, chord in enumerate(harmony[1:], 1):
            weights = (
                1
                if by_beat is None
                else self.harmony.weights(chord, t % 4 if by_beat else None)
            )
            if t % 4 == 0 and register_strength:
                weights = weights * self.register_weights(
                    prefix[:, -4], register_strength
                )
            pitch = self.draw(self.probabilities(prefix) * weights, rng)
            prefix = torch.cat((prefix, pitch), dim=1)
        return prefix[:, 1:]

    def bridges(
        self,
        initial: Tensor,
        chart: list[list[Chord]],
        *,
        seed: int,
        targets: Tensor | None,
        harmonic_fills: bool,
        register_strength: float = 0.5,
        backward_meter: bool = False,
        rule: NoteRule | None = None,
        practice_plan: Sequence[PracticeBar] | None = None,
    ) -> tuple[Tensor, float]:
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
        rng = torch.Generator().manual_seed(seed)
        prefix = initial
        clips = len(initial)
        k = self.candidates
        effective_sizes = []
        for bar, (current, upcoming) in enumerate(zip(chart, chart[1:])):
            current_practice = practice_plan[bar]
            upcoming_rule = practice_plan[bar + 1].rule
            # All candidates share the committed history and its last downbeat.
            trials = prefix[:, -self.context :].repeat_interleave(k, dim=0)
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
                proposal = self.probabilities(trials) * weights
                if current_practice.rule is not None:
                    proposal = proposal * current_practice.rule(
                        trials[:, -1], current[beat], original_beat
                    )
                next_note = self.draw(proposal, rng)
                trials = torch.cat((trials, next_note), dim=1)
            landing = self.probabilities(trials)
            if upcoming_rule is not None:
                # The next bar owns its downbeat, including at exercise switches.
                # Preserve legal probability mass rather than renormalizing it.
                landing = landing * upcoming_rule(trials[:, -1], upcoming[0], 0)
            if targets is None:
                weights = self.harmony.weights(upcoming[0], 0)
                landing_weights = weights * self.register_weights(
                    prefix[:, -1], register_strength
                )
                mass = landing_mass(landing.reshape(clips, k, 128), landing_weights)
            else:
                landing_weights = None
                wanted = targets[:, bar + 1 : bar + 2].repeat_interleave(k, dim=0)
                mass = landing.gather(-1, wanted).reshape(clips, k)
            effective_sizes.append(
                (mass.sum(dim=1).square() / mass.square().sum(dim=1)).mean().item()
            )
            selected = self.draw(mass, rng)[:, 0] + torch.arange(clips) * k
            if landing_weights is None:
                assert targets is not None
                last = targets[:, bar + 1 : bar + 2]
            else:
                last = self.draw(landing[selected] * landing_weights, rng)
            prefix = torch.cat((prefix, trials[selected, -3:], last), dim=1)
        # Keep the final landing. Metrics can slice it off; an audition shouldn't.
        return prefix[:, 1:], sum(effective_sizes) / len(effective_sizes)


def metrics(clips: Tensor, chart: list[list[Chord]]) -> dict:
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


@torch.inference_mode()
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
    torch.set_num_threads(2)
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
    model = make_model("gpt", info["context"])
    model.load_state_dict(
        torch.load(args.checkpoint / "gpt.pt", map_location="cpu", weights_only=True)
    )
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
        elapsed = perf_counter() - start
        assert clips.shape == (args.clips, 129) and bool(PLAYABLE[clips].all())
        if mode in {"pure", "guided"}:
            torch.testing.assert_close(clips[:, ::4], skeleton)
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
