from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from fractions import Fraction
from io import BytesIO
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET
from zipfile import ZipFile

SCORE_EXTENSIONS = {".musicxml", ".xml", ".mxl"}
SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def score_bytes(path: Path):
    """Accept the original FiloBass zip, or a folder of extracted scores."""
    if path.is_dir():
        for file in sorted(path.rglob("*")):
            if file.suffix.lower() in SCORE_EXTENSIONS:
                yield file.relative_to(path).as_posix(), file.read_bytes()
    else:
        with ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if (
                    "__MACOSX" not in name
                    and PurePosixPath(name).suffix.lower() in SCORE_EXTENSIONS
                ):
                    yield name, archive.read(name)


def xml_root(name: str, data: bytes) -> ET.Element:
    if name.lower().endswith(".mxl"):
        with ZipFile(BytesIO(data)) as archive:
            container = ET.fromstring(archive.read("META-INF/container.xml"))
            rootfile = container.find(".//{*}rootfile")
            if rootfile is None:
                raise ValueError(f"{name}: no score in MXL container")
            data = archive.read(rootfile.attrib["full-path"])
    root = ET.fromstring(data)
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    return root


type Chord = tuple[int, str, str]  # Root pitch class, quality, display symbol.
type Beat = tuple[int | None, Chord | None]


def score_grid(score: ET.Element) -> Iterator[tuple[Fraction, list[Beat]]]:
    """Yield exact measure length and (sounding pitch, chord root/quality/label) per beat."""
    parts = score.findall("part")
    if len(parts) != 1:
        raise ValueError(f"expected one bass part, got {len(parts)}")
    divisions = 1
    transpose = 0
    chord = None
    for measure in parts[0].findall("measure"):
        cursor = end = onset = Fraction(0)
        pitches: list[tuple[Fraction, Fraction, int]] = []
        harmony = []
        for event in measure:
            if event.tag == "attributes":
                divisions = int(event.findtext("divisions", str(divisions)))
                transposition = event.find("transpose")
                if transposition is not None:
                    transpose = int(transposition.findtext("chromatic", "0"))
                    transpose += 12 * int(transposition.findtext("octave-change", "0"))
            if event.tag == "harmony":
                root_name = event.findtext("root/root-step")
                kind = event.find("kind")
                if root_name is not None and kind is not None:
                    alter = int(event.findtext("root/root-alter", "0"))
                    symbol = kind.get("text", kind.text or "")
                    spelling = root_name + ("#" * alter if alter >= 0 else "b" * -alter)
                    onset_beats = (
                        cursor + Fraction(event.findtext("offset", "0")) / divisions
                    )
                    harmony.append(
                        (
                            onset_beats,
                            (
                                (SEMITONE[root_name] + alter) % 12,
                                symbol,
                                spelling + symbol,
                            ),
                        )
                    )
            if event.tag not in {"note", "forward", "backup"}:
                continue
            duration = Fraction(int(event.findtext("duration", "0")), divisions)
            if event.tag == "backup":
                cursor -= duration
                continue
            if event.tag == "forward":
                cursor += duration
                end = max(end, cursor)
                continue
            if event.find("grace") is not None:
                continue
            if event.find("chord") is None:
                onset = cursor
                cursor += duration
            stop = onset + duration
            end = max(end, stop)
            pitch = event.find("pitch")
            if pitch is not None and duration:
                step = SEMITONE[pitch.findtext("step", "")]
                midi = (
                    12 * (int(pitch.findtext("octave", "0")) + 1)
                    + step
                    + int(pitch.findtext("alter", "0"))
                    + transpose
                )
                if not 0 <= midi < 128:
                    raise ValueError(f"out-of-range MIDI pitch {midi}")
                pitches.append((onset, stop, midi))
        beats = []
        changes = iter(sorted(harmony, key=lambda event: event[0]))
        change = next(changes, None)
        for beat in range(end.__ceil__()):
            while change is not None and change[0] <= beat:
                chord = change[1]
                change = next(changes, None)
            sounding = [pitch for start, stop, pitch in pitches if start <= beat < stop]
            beats.append((min(sounding) if sounding else None, chord))
        # Pickup/anticipatory symbols late in a bar can carry into the next bar.
        if harmony:
            chord = max(reversed(harmony), key=lambda event: event[0])[1]
        yield end, beats


def quarter_notes(score: ET.Element) -> list[list[int]]:
    """Return monophonic sounding quarter notes; rests split runs."""
    runs: list[list[int]] = [[]]
    for _, beats in score_grid(score):
        for pitch, _ in beats:
            if pitch is not None:
                runs[-1].append(pitch)
            elif runs[-1]:
                runs.append([])
    return [run for run in runs if run]


def prepare(path: Path, groups: dict[str, str]) -> list[dict]:
    records = []
    candidates = list(score_bytes(path))
    # The FiloBass release contains both full scores and edited copies of the
    # same recordings. Never let the same performance enter both splits.
    has_full_scores = any(
        PurePosixPath(name).parent.name == "musicxml" for name, _ in candidates
    )
    for name, data in candidates:
        if has_full_scores and PurePosixPath(name).parent.name == "musicxml_no_repeats":
            continue
        score = xml_root(name, data)
        if score.tag != "score-partwise":
            if score.tag == "score-timewise":
                raise ValueError(f"{name}: score-timewise format is not supported")
            continue  # Other XML in the archive is metadata, not a score.
        run_list = quarter_notes(score)
        records.append(
            {
                "score": name,
                "group": groups.get(name, PurePosixPath(name).stem),
                "runs": run_list,
            }
        )
    if not records:
        raise ValueError(
            "No MusicXML scores found; pass the FiloBass ZIP or a scores folder"
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--groups",
        type=Path,
        help="Optional JSON mapping each archive-relative score path to a tune ID",
    )
    args = parser.parse_args()
    groups = json.loads(args.groups.read_text()) if args.groups else {}
    records = prepare(args.source, groups)
    args.output.write_text(json.dumps(records) + "\n")
    print(
        f"{len(records)} scores, {sum(len(run) for row in records for run in row['runs'])} sounding quarter-note tokens"
    )


if __name__ == "__main__":
    main()
