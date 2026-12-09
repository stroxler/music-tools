# Walking Bass Lab

What can a tiny pitch-only CPU model learn about walking bass, and what can we teach its **decoder** using ordinary data analysis? The code separates those two jobs. The same chord tables steer a next-note model or a masked diffusion model; the same skeleton can come from a Markov planner or from a player.

## Run it

From this directory, use Python 3.12+ and a [CPU PyTorch install](https://pytorch.org/get-started/locally/). The reference environment uses Python 3.12, Torch 2.7.1, JAX 0.5.3, and Pyrefly 1.5.2.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e '.[dev,jax]' 'torch==2.7.1' 'jax==0.5.3'
pyrefly check
JAX_PLATFORMS=cpu python -m pytest -q
```

Without `uv`, use `python3.12 -m venv .venv` and `python -m pip install` with the same arguments. On Apple Silicon, the standard macOS Torch wheel works; the trainer uses CPU tensors.

Open `viewer/index.html` for a small **hand-written** example. The viewer is static and works offline. No recordings, transcriptions, or model weights are bundled. Use the [FiloBass release](https://zenodo.org/records/10069709), a ZIP with just the MusicXML scores, or the extracted scores directory. Set `SCORES` to that path.

```sh
python -m walking_bass.prepare "$SCORES" corpus.json
# Four models, 3,000 steps each. For a quick smoke test, add --models gpt
# and use --steps 100 and a different output directory.
time python -m walking_bass.train corpus.json run32 --context 32 --steps 3000 --threads 2 --transpose
python -m walking_bass.curves run32/metrics.json run32/loss.html

# Keep each audition separate and leave the hand-written preview intact.
cp -R viewer run32/practice
python -m walking_bass.practice "$SCORES" run32 run32/practice
# Open run32/practice/index.html to hear the unrestricted, steps-only, and triad variants.
```

For the walkthrough, see [AGENTS.md](AGENTS.md). Run `pyrefly check docs/shape_errors.py` to see two intentional shape diagnostics; that file is excluded from the regular check.

| Read first | What to look for |
|---|---|
| `walking_bass/models.py` | MLP, GRU, tiny GPT and bidirectional denoiser; tokens, attention heads and pitch logits |
| `walking_bass/pitch_statistics.py`, `harmony.py`, `register_pitch.py` | Events → counts by chord quality, beat and relative pitch class; gentle smoothing and register-aware downbeats |
| `walking_bass/probability.py`, `steer.py` | From independent note preferences to `[Clip, Candidate, Pitch]` lookahead; hard masks and fixed anchors |
| `walking_bass/diffusion_schedules.py` | Same weights, different reveal orders; an optional second pass resamples two bars at a time |
| `walking_bass/jax_kernels.py`, `tests/test_jax_parity.py` | JAX versions of the history MLP, harmonic statistics and landing math; same numbers across libraries |

The JAX module is a runnable companion, **not** a second end-to-end trainer. It uses runtime jaxtyping checks at the JAX function boundary; the tested JAX configuration does not provide native static shapes. The native Torch annotations carry shape relationships further through the implementation. See [Shapes and the math](docs/shapes-and-math.md).

## Website

Open `site/index.html` in a browser for the overview, rendered equations, bibliography, and links into the shared viewer. No build is needed to use it. See [the site guide](site/README.md) for demo JSON and how to refresh the snapshot.

## More reproductions

```sh
python -m walking_bass.train corpus.json reverse32 --context 32 --steps 3000 --threads 2 --transpose --backward --models gru gpt
cp -R viewer run32/backward
python -m walking_bass.backward_audition "$SCORES" run32 reverse32 run32/backward
cp -R viewer run32/strategic
python -m walking_bass.strategic_practice "$SCORES" run32 run32/strategic
cp -R viewer run32/diffusion-bridges
python -m walking_bass.diffusion_bridges "$SCORES" run32 run32/diffusion-bridges
cp -R viewer run32/diffusion-schedules
python -m walking_bass.diffusion_schedules "$SCORES" run32 run32/diffusion-schedules
```

Read training and held-out **curves** before choosing a checkpoint: more steps can overfit. The split is by tune, the two released versions of each score aren't mixed, and transposition is training-only. A raw perplexity number does not compare the diffusion and next-note tasks. Tests check axis order against a scalar oracle, backend parity, exact hard constraints, fixed downbeats, and future-note leakage. The audition keeps tempo, chart and anchors fixed for comparisons where that’s the intended control. Listen as well as measure: a feature count isn't a musical quality score.
