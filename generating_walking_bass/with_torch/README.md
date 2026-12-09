# Torch reference

This directory preserves the original Torch implementation of Walking Bass Lab, its tests, and its Pyrefly shape examples. The active project one directory up uses native JAX shape stubs. Keep the environments separate: both snapshots use the package name `walking_bass`.

```sh
cd generating_walking_bass/with_torch
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev,jax]' 'torch==2.7.1' 'jax==0.5.3'
.venv/bin/pyrefly check
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q
# Optional: observe the two intended shape diagnostics.
.venv/bin/pyrefly check docs/shape_errors.py
```

The optional JAX dependency here is for the original Torch-to-JAX parity tests; it is not used by Torch training or decoding. The viewer and JSON formats are shared with the parent project. To reproduce the reference run on Apple Silicon, pass the FiloBass scores and write the outputs into a fresh directory:

```sh
.venv/bin/python -m walking_bass.prepare "$SCORES" corpus.json
.venv/bin/python -m walking_bass.train corpus.json run32-torch --context 32 --steps 3000 --threads 2 --transpose
.venv/bin/python -m walking_bass.curves run32-torch/metrics.json run32-torch/loss.html
cp -R ../viewer run32-torch/practice
.venv/bin/python -m walking_bass.practice "$SCORES" run32-torch run32-torch/practice
```

The generated practice clips are in `run32-torch/practice/sample-data.js`. Open that directory's `index.html` without a `?demo=` query to play them. Reference checkpoints use `.pt`; the JAX trainer writes `.npz` checkpoints instead.
