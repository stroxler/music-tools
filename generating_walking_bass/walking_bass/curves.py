"""Turn the trainer's metric history into an offline SVG lesson, one panel per model."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path


def panel(row: dict) -> str:
    history = row["history"]
    final = history[-1]["step"]
    bottom, top = 153, 15
    low = min(p[key] for p in history for key in ("train_ce", "validation_ce"))
    high = max(p[key] for p in history for key in ("train_ce", "validation_ce"))
    high = max(low + 0.01, high)

    def path(key: str) -> str:
        return " ".join(
            f"{42 + p['step'] / final * 320:.1f},{bottom - (p[key] - low) / (high - low) * (bottom - top):.1f}"
            for p in history
        )

    return f'''<section><h2>{escape(row["model"])}</h2><p>{escape(row["objective"])} · {row["train_seconds"]:.2f} s training</p>
<svg role="img" aria-label="Loss by training step" viewBox="0 0 390 185">
<path d="M42 {top}V{bottom}H365" fill="none" stroke="currentColor"/>
<text x="4" y="{top + 4}">{high:.2f}</text><text x="4" y="{bottom + 4}">{low:.2f}</text>
<text x="42" y="174">0</text><text x="326" y="174">{final}</text>
<polyline points="{path("train_ce")}" fill="none" stroke="currentColor"/>
<polyline points="{path("validation_ce")}" fill="none" stroke="currentColor" stroke-dasharray="5 3"/>
</svg></section>'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run = json.loads(args.metrics.read_text())
    text = "".join(panel(row) for row in run["models"])
    backend = (
        f'JAX {run["jax"]} on {run["backend"].upper()}'
        if "jax" in run
        else f'Torch on {run["threads"]} CPU threads'
    )
    args.output.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Training curves</title>
<style>:root{{color-scheme:light dark}}body{{font:16px system-ui;margin:2rem}}main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:2rem}}svg{{width:100%;max-height:220px}}svg text{{font:11px system-ui;fill:currentColor}}</style>
<h1>FiloBass training curves</h1><p>Solid: mean training loss in each checkpoint interval. Dashed: held-out loss. The horizontal axis is optimizer updates. Loss is in nats.</p>
<p>Diffusion's validation task is masked-note recovery, not next-pitch prediction. Do not compare its y-axis to the autoregressive objectives, or compare training and held-out diffusion losses as if they had the same masking process.</p>
<p>{run["context"]} beats per crop · {escape(backend)} · seed {run["seed"]}.</p><main>{text}</main></html>""")


if __name__ == "__main__":
    main()
