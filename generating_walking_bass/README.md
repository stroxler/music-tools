# Walking Bass Lab

What can a tiny pitch-only CPU model learn about walking bass, and what can we teach its **decoder** using ordinary data analysis? The same chord tables steer a next-note model or a masked diffusion model, and the same downbeat skeleton can come from a Markov planner or from a player.

The active implementation uses JAX on CPU and native Pyrefly shape types (`jax-pyrefly-stubs`), not jaxtyping. The original [Torch reference](with_torch/README.md) keeps the same musical experiments and its own set of Pyrefly shape checks.

## Run it

From this directory, install Python 3.12+ and the development extras:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
source .venv/bin/activate
pyrefly check
JAX_PLATFORMS=cpu python -m pytest -q
```

Without `uv`, use `python3.12 -m venv .venv` and `python -m pip install -e '.[dev]'` in the activated environment. The project pins JAX 0.12.1 and Pyrefly/stubs 1.5.3. `JAX_PLATFORMS=cpu` selects CPU even on machines with another accelerator installed.

Open `viewer/index.html` for a small **hand-written** example. The viewer is static and works offline. No recordings, transcriptions, or model weights are bundled. Use the [FiloBass release](https://zenodo.org/records/10069709), a ZIP with just the MusicXML scores, or the extracted scores directory. Set `SCORES` to that path.

```sh
export JAX_PLATFORMS=cpu
python -m walking_bass.prepare "$SCORES" corpus.json
# Four models, 3,000 steps each. For a quick smoke test, add --models gpt
# and use --steps 100 and a different output directory.
time python -m walking_bass.train corpus.json run32-jax --context 32 --steps 3000 --transpose
python -m walking_bass.curves run32-jax/metrics.json run32-jax/loss.html

# Keep each audition separate and leave the hand-written preview intact.
cp -R viewer run32-jax/practice
python -m walking_bass.practice "$SCORES" run32-jax run32-jax/practice
# Open run32-jax/practice/index.html to hear the unrestricted, steps-only, and triad variants.
```

For the walkthrough, see [AGENTS.md](AGENTS.md). Run `pyrefly check docs/shape_errors.py` to see two intentional shape diagnostics; that file is excluded from the regular check.

| Read first | What to look for |
|---|---|
| `walking_bass/models.py` | MLP, GRU, tiny GPT and bidirectional denoiser; tokens, attention heads and pitch logits |
| `walking_bass/pitch_statistics.py`, `harmony.py`, `register_pitch.py` | Events → counts by chord quality, beat and relative pitch class; gentle smoothing and register-aware downbeats |
| `walking_bass/probability.py`, `steer.py` | From independent note preferences to `[Clip, Candidate, Pitch]` lookahead; hard masks and fixed anchors |
| `walking_bass/diffusion_schedules.py` | Same weights, different reveal orders; an optional second pass resamples two bars at a time |
| `walking_bass/checkpoint.py` | Store model leaves as `.npz` and reconstruct the JAX parameter tree without pickling; Torch `.pt` files remain usable with the reference project |

## Website

Open `site/index.html` in a browser for the overview, rendered equations, bibliography, and links into the shared viewer. No build is needed to use it. See [the site guide](site/README.md) for demo JSON and how to refresh the snapshot.

## More reproductions

```sh
python -m walking_bass.train corpus.json reverse32-jax --context 32 --steps 3000 --transpose --backward --models gru gpt
cp -R viewer run32-jax/backward
python -m walking_bass.backward_audition "$SCORES" run32-jax reverse32-jax run32-jax/backward
cp -R viewer run32-jax/strategic
python -m walking_bass.strategic_practice "$SCORES" run32-jax run32-jax/strategic
cp -R viewer run32-jax/diffusion-bridges
python -m walking_bass.diffusion_bridges "$SCORES" run32-jax run32-jax/diffusion-bridges
cp -R viewer run32-jax/diffusion-schedules
python -m walking_bass.diffusion_schedules "$SCORES" run32-jax run32-jax/diffusion-schedules
```

Read training and held-out **curves** before choosing a checkpoint: more steps can overfit. The split is by tune, the two released versions of each score aren't mixed, and transposition is training-only. A raw perplexity number does not compare the diffusion and next-note tasks. Tests check axis order against a scalar oracle, backend parity, exact hard constraints, fixed downbeats, and future-note leakage. The audition keeps tempo, chart and anchors fixed for comparisons where that’s the intended control. Listen as well as measure: a feature count isn't a musical quality score.
