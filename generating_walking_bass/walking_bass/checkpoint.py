"""Persist model arrays without serializing Python objects or executable code."""

from __future__ import annotations

from pathlib import Path

import jax
from jax import numpy as jnp, random
import numpy as np

from .models import PitchModel, make_model


def save_model(path: Path, name: str, model: PitchModel) -> None:
    leaves = jax.tree.leaves(model)
    np.savez(path / f"{name}.npz", *(np.asarray(leaf) for leaf in leaves))


def restore_model(path: Path, name: str, context: int) -> PitchModel:
    template = make_model(name, context, random.key(0))
    leaves, tree = jax.tree.flatten(template)
    with np.load(path / f"{name}.npz", allow_pickle=False) as archive:
        keys = [f"arr_{i}" for i in range(len(leaves))]
        if set(archive.files) != set(keys):
            raise ValueError(f"Incorrect number of model arrays for {name}")
        arrays = [jnp.asarray(archive[key]) for key in keys]
    if any(
        actual.shape != expected.shape or actual.dtype != expected.dtype
        for actual, expected in zip(arrays, leaves, strict=True)
    ):
        raise ValueError(f"Incompatible checkpoint shapes or dtypes for {name}")
    return jax.tree.unflatten(tree, arrays)


def load_model(path: Path, name: str, context: int) -> PitchModel:
    model = restore_model(path, name, context)
    # Pass model leaves as JIT arguments, rather than embedding weights as constants.
    predict = jax.jit(lambda model, tokens: model(tokens))
    return lambda tokens: predict(model, tokens)
