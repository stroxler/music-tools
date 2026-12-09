"""Refresh the checked-in overview, or refresh it and the player data from a run.

Neither Python nor a build step is needed to open the published pages.
"""

from __future__ import annotations

import argparse
import json
import re
from html import escape, unescape
from pathlib import Path
from shutil import copyfile
from string import Template

from latex2mathml.converter import convert

SITE = Path(__file__).resolve().parent
VIEWER = SITE.parent / "viewer"
CODE = "https://github.com/stroxler/music-tools/blob/main/generating_walking_bass"
MODULES = {
    "restricted-practice": "practice",
    "harmonic-steering": "steer",
    "strategic-practice": "strategic_practice",
    "forward-backward": "backward_audition",
    "diffusion-bridges": "diffusion_bridges",
    "diffusion-reveal-order": "diffusion_schedules",
    "training": "train",
}
TRAINED_MODELS = (
    ("mlp", "History MLP"),
    ("gru", "GRU"),
    ("gpt", "Tiny GPT"),
    ("diffusion", "Masked diffusion"),
)


def render_math(html: str) -> str:
    def replace(match: re.Match[str]) -> str:
        block, inline = match.groups()
        tex = unescape((block if block is not None else inline).strip())
        math = convert(tex, display="block" if block is not None else "inline")
        head, content = math.split(">", 1)
        annotated = (f'{head}><semantics>{content.removesuffix("</math>")}'
                     f'<annotation encoding="application/x-tex">{escape(tex)}</annotation>'
                     '</semantics></math>')
        return f'<div class="equation">{annotated}</div>' if block is not None else annotated

    return re.sub(r"\\\[(.*?)\\\]|\\\((.*?)\\\)", replace, html, flags=re.DOTALL)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def generated_data(path: Path):
    """Read the experiment scripts' two JSON assignments; never execute JavaScript."""
    text = path.read_text(encoding="utf-8")
    result = []
    for name in ("NOODLING_SAMPLES", "NOODLING_CHART"):
        start = text.index(f"globalThis.{name} = ") + len(f"globalThis.{name} = ")
        payload, _ = json.JSONDecoder().raw_decode(text[start:])
        result.append(payload)
    return result


def refresh_demos(run: Path, demo_data: Path, notes: dict) -> None:
    bundles = {}
    for slug, description in notes.items():
        if slug == "training":
            clips = [
                {"label": label, "clips": load(run / f"{name}-samples.json")}
                for name, label in TRAINED_MODELS
            ]
            chart = []
        else:
            clips, chart = generated_data(demo_data / slug / "sample-data.js")
        settings = description["settings"]
        if {collection["label"] for collection in clips} != settings.keys():
            raise ValueError(f"Sample labels and descriptions differ: {slug}")
        for collection in clips:
            collection["description"] = settings[collection["label"]]
        default = description.get("default_setting")
        if default is not None:
            if default not in settings:
                raise ValueError(f"Unknown default setting for {slug}: {default}")
            clips.sort(key=lambda collection: collection["label"] != default)
        bundles[slug] = dict(
            title=description["title"], intro=description["intro"],
            source=f"{CODE}/walking_bass/{MODULES[slug]}.py",
            chart=chart, collections=clips,
        )
    copyfile(run / "loss.html", SITE / "training-curves.html")
    (VIEWER / "demo-data.js").write_text(
        "// Generated snapshot. See site/README.md to refresh.\n"
        "globalThis.WALKING_BASS_DEMOS = " + json.dumps(bundles, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="forward training run with loss.html")
    parser.add_argument("--demo-data", type=Path, help="folder with one data directory per demo slug")
    args = parser.parse_args()
    if (args.run is None) != (args.demo_data is None):
        parser.error("pass --run and --demo-data together, or neither")
    notes = load(SITE / "demo-notes.json")
    cards = "\n".join(
        f'<a class="card" href="../viewer/index.html?demo={slug}">'
        f'<strong>{escape(entry["title"])}</strong><small>{escape(entry["intro"])}</small></a>'
        for slug, entry in notes.items()
    )
    source = Template((SITE / "overview.html.in").read_text(encoding="utf-8"))
    html = render_math(source.substitute(code=CODE, demos=cards))
    if args.run is not None:
        refresh_demos(args.run, args.demo_data, notes)
    (SITE / "index.html").write_text("<!-- Browse this page directly. To edit, see overview.html.in. -->\n" + html, encoding="utf-8")


if __name__ == "__main__":
    main()
