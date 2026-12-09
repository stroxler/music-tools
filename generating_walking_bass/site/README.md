# Walking Bass Lab website

**Open `site/index.html` in a browser.** It already contains rendered MathML and links to the original player: for example, `viewer/index.html?demo=restricted-practice`. There is no build, server, or network dependency for playback or equations. The two directories share `viewer/lab.css`; keep them next to each other when copying the site or serving it on GitHub Pages. Plain `viewer/index.html` still opens the hand-written preview or the local `sample-data.js`.

## Demo data

Use **Save demo JSON** in the player to get a full, editable example. Reload it with the same file picker; data stays on the device. Training `*-samples.json` files still work. A demo file has this shape:

```json
{
  "title": "My experiment",
  "intro": "What to compare across settings.",
  "collections": [
    {
      "label": "Setting name",
      "description": "What the model or decoder did, and what to listen for.",
      "clips": [[36, 38, 39, 40, 41, 45, 43, 42, 43, 46, 45, 44, 43, 39, 38, 37]],
      "clip_notes": ["An optional note specific to the first clip."]
    }
  ]
}
```

Clips are lists of 16, 32, 128, or 129 MIDI pitches. An optional shared `chart` contains one object per pitch, with a `label` and optional MIDI `voicing` list. Set `with_chart: false` on a setting that should ignore the chart. The strategic practice data also carries a `practice` array: one label per bar, plus the next downbeat. The built-in demo bundle uses the same data format, stored as a local script so it loads from `file://` as well as HTTPS without fetching JSON.

## Change the overview or refresh the demo snapshot

This step is for authors, not visitors. With the project environment active, install `site/requirements.txt`. Edit `site/overview.html.in` for the overview and its LaTeX equations. `python site/build.py` refreshes `site/index.html`, including the rendered equations. The source LaTeX is preserved in the MathML annotations.

On this branch, the checked-in viewer snapshot is still the Torch audition. To preview a freshly generated JAX run without overwriting it, assemble a standalone site inside the run directory:

```sh
SCORES=/path/to/FiloBass_v1.0.0.zip
RUN=run32-jax
REVERSE=reverse32-jax
DEMO_DATA="$RUN/site-data"
export JAX_PLATFORMS=cpu
python -m walking_bass.train corpus.json "$REVERSE" --context 32 --steps 3000 --transpose --backward --models gru gpt
python -m walking_bass.curves "$RUN/metrics.json" "$RUN/loss.html"

python -m walking_bass.practice "$SCORES" "$RUN" "$DEMO_DATA/restricted-practice"
python -m walking_bass.steer "$SCORES" "$RUN" "$DEMO_DATA/harmonic-steering"
python -m walking_bass.strategic_practice "$SCORES" "$RUN" "$DEMO_DATA/strategic-practice"
python -m walking_bass.backward_audition "$SCORES" "$RUN" "$REVERSE" "$DEMO_DATA/forward-backward"
python -m walking_bass.diffusion_bridges "$SCORES" "$RUN" "$DEMO_DATA/diffusion-bridges"
python -m walking_bass.diffusion_schedules "$SCORES" "$RUN" "$DEMO_DATA/diffusion-reveal-order"
mkdir "$RUN/preview"
cp -R site viewer "$RUN/preview/"
python "$RUN/preview/site/build.py" --run "$RUN" --demo-data "$DEMO_DATA"
open "$RUN/preview/site/index.html"
```

The snapshots include generated MIDI pitches, the audition chord chart, and the loss curves. They do not include the FiloBass archive, performance audio, or model checkpoints. Source links assume the project is merged at `stroxler/music-tools` → `main` → `generating_walking_bass/`.

For GitHub Pages, see [Publishing Music Tools](../../pages/README.md). The release uses the committed snapshot, not your working files.
