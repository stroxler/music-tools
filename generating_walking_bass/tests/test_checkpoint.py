from pathlib import Path

import numpy as np
import pytest
from jax import numpy as jnp, random

from walking_bass.checkpoint import load_model, restore_model, save_model
from walking_bass.models import make_model
from walking_bass.train import MODELS


@pytest.mark.parametrize("name", MODELS)
def test_checkpoint_round_trip_preserves_predictions(tmp_path: Path, name: str):
    model = make_model(name, 16, random.key(42))
    tokens = jnp.arange(16)[None, :]
    save_model(tmp_path, name, model)
    np.testing.assert_allclose(
        load_model(tmp_path, name, 16)(tokens), model(tokens), atol=1e-5
    )


def test_checkpoint_rejects_wrong_width(tmp_path: Path):
    model = make_model("gpt", 16, random.key(42))
    save_model(tmp_path, "gpt", model)
    with pytest.raises(ValueError, match="checkpoint shapes"):
        restore_model(tmp_path, "gpt", 32)
