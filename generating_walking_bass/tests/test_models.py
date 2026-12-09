from pathlib import Path
from zipfile import ZipFile

import jax
import numpy as np
import optax
import pytest
from jax import numpy as jnp, random

from walking_bass.augment import FOURTH, HIGH_D, LOW_E, transpose_batch
from walking_bass.diffusion import corrupt, denoise, training_example
from walking_bass.models import (
    BOS,
    MASK,
    PitchModel,
    join_heads,
    make_model,
    note_losses,
    previous_notes,
    split_heads,
)
from walking_bass.prepare import prepare
from walking_bass.train import MODELS, Track, make_train_step, sample, split_windows


def test_shape_and_time_alignment() -> None:
    notes = jnp.array([[43, 45, 47], [42, 41, 38]])
    np.testing.assert_array_equal(
        previous_notes(notes), jnp.array([[BOS, 43, 45], [BOS, 42, 41]])
    )
    logits = 20 * jax.nn.one_hot(notes, 128)
    assert float(note_losses(logits, notes).max()) < 1e-5
    channels = random.normal(random.key(7), (2, 7, 48))
    assert split_heads(channels).shape == (2, 3, 7, 16)
    np.testing.assert_array_equal(join_heads(split_heads(channels)), channels)


@pytest.mark.parametrize("name", ("mlp", "gru", "gpt"))
def test_no_future_leakage(name: str) -> None:
    model = make_model(name, 16, random.key(29))
    one = jnp.array([[BOS, 40, 42, 43, 44, 45, 46]])
    two = jnp.array([[BOS, 40, 42, 43, 30, 31, 32]])
    np.testing.assert_allclose(model(one)[:, :4], model(two)[:, :4], atol=1e-6)


def test_diffusion_can_use_notes_to_the_right() -> None:
    model = make_model("diffusion", 16, random.key(29))
    one = jnp.array([[MASK, 40, 42]])
    two = jnp.array([[MASK, 40, 43]])
    assert not np.allclose(model(one)[:, 0], model(two)[:, 0])


def test_diffusion_masks_per_example_and_preserves_pins() -> None:
    clean = jnp.array([[40, 42, 43], [50, 51, 53]])
    noise = jnp.array([[0.1, 0.2, 0.9], [0.1, 0.2, 0.9]])
    noisy, hidden = corrupt(clean, jnp.array([[0.0], [0.5]]), noise)
    np.testing.assert_array_equal(noisy, [[40, 42, 43], [MASK, MASK, 53]])
    model = make_model("diffusion", 16, random.key(29))
    result = jax.jit(lambda m, n, k: denoise(m, n, k))(model, noisy, random.key(14))
    np.testing.assert_array_equal(jnp.where(hidden, clean, result), clean)
    assert bool(((0 <= result) & (result < 128)).all())


def test_denoise_does_not_revise_earlier_reveals() -> None:
    def count_model(notes):
        # Every remaining mask gets a proposal equal to the current mask count.
        # A decoder that keeps revising would end with a single proposed value.
        remaining = (notes == MASK).sum(axis=1, keepdims=True)
        at_proposal = jnp.arange(128) == remaining[:, :, None]
        return jnp.where(at_proposal, 0.0, -jnp.inf).repeat(notes.shape[1], axis=1)

    notes = jnp.full((1, 32), MASK).at[0, 0].set(40)
    result = denoise(count_model, notes, random.key(14), steps=2)
    assert result[0, 0] == 40
    assert result[0, 1:].max() == 31
    assert 0 < result[0, 1:].min() < 31


def test_diffusion_occasionally_starts_fully_masked() -> None:
    clean = jnp.full((256, 32), 40)
    example = jax.jit(lambda notes, key: training_example(notes, key))
    noisy, hidden = example(clean, random.key(41))
    np.testing.assert_array_equal(noisy, jnp.where(hidden, MASK, clean))
    # With 32 positions, fully masked crops are not just near-certain coin tosses.
    assert int(hidden.all(axis=1).sum()) > 16
    assert bool(hidden.any(axis=1).any()) and bool((~hidden).any())


def test_transposition_is_constant_per_crop_and_respects_range() -> None:
    pitches = jnp.array([[28, 29, 32], [57, 61, 62], [20, 24, 26], [28, 62, 32]])
    transpose = jax.jit(lambda notes, key: transpose_batch(notes, key))
    for key in random.split(random.key(23), 12):
        shifted, shifts = transpose(pitches, key)
        assert shifts.shape == (4, 1)
        assert bool((jnp.abs(shifts) <= FOURTH).all())
        np.testing.assert_array_equal(shifted, pitches + shifts)
        assert bool(((LOW_E <= shifted[:2]) & (shifted[:2] <= HIGH_D)).all())
        np.testing.assert_array_equal(shifts[2:], [[0], [0]])


@pytest.mark.parametrize("context", (16, 32))
@pytest.mark.parametrize("name", MODELS)
def test_optimizer_and_sampling_on_toy_notes(name: str, context: int) -> None:
    model = make_model(name, context, random.key(37))
    notes = random.randint(random.key(14), (3, context), 34, 54)
    optimizer = optax.adamw(1e-3)
    step = make_train_step(
        optimizer, diffusion=name == "diffusion", transpose=True, batch_size=3
    )
    state = optimizer.init(jax.tree.leaves(model))
    data_key, noise_key, shift_key = random.split(random.key(29), 3)
    updated, _, value, _ = step(model, state, notes, data_key, noise_key, shift_key)
    assert bool(jnp.isfinite(value))
    assert any(
        not np.array_equal(before, after)
        for before, after in zip(jax.tree.leaves(model), jax.tree.leaves(updated), strict=True)
    )
    generated = sample(updated, name, context, 37, count=3)
    assert generated.shape == (3, context)
    assert bool(((0 <= generated) & (generated < 128)).all())


def test_song_groups_do_not_cross_splits() -> None:
    rows: list[Track] = [
        {"group": f"tune{i}", "score": f"{i}-{take}.xml", "runs": [[40 + i] * 38]}
        for i in range(5)
        for take in range(2)
    ]
    train, val, groups = split_windows(rows, 16, 37)
    assert set(train.flatten().tolist()).isdisjoint(val.flatten().tolist())
    assert len(groups) == 1 and train.shape == (8 * 23, 16) and val.shape == (4, 16)


def test_archive_quarter_grid_and_rest_boundaries(tmp_path: Path) -> None:
    xml = """<score-partwise><part id='bass'><measure number='1'>
      <attributes><divisions>2</divisions></attributes>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>1</duration></note>
      <note><pitch><step>F</step><octave>2</octave></pitch><duration>1</duration></note>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>2</duration></note>
      <note><rest/><duration>2</duration></note>
      <note><grace/><pitch><step>C</step><octave>3</octave></pitch></note>
      <note><pitch><step>B</step><alter>-1</alter><octave>2</octave></pitch><duration>2</duration></note>
    </measure><measure number='2'>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration></note>
    </measure></part></score-partwise>"""
    path = tmp_path / "fixture.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("scores/example.musicxml", xml)
    assert prepare(path, {}) == [
        {
            "score": "scores/example.musicxml",
            "group": "example",
            "runs": [[40, 43], [46, 48, 48]],
        }
    ]


@pytest.mark.parametrize(
    "transpose",
    (
        "<chromatic>-12</chromatic>",
        "<chromatic>0</chromatic><octave-change>-1</octave-change>",
    ),
)
def test_filobass_uses_concert_pitch_and_one_version(
    tmp_path: Path, transpose: str
) -> None:
    score = f"""<score-partwise><part id='bass'><measure number='1'>
      <attributes><transpose>{transpose}</transpose></attributes>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>1</duration></note>
      <note><chord/><pitch><step>B</step><octave>2</octave></pitch><duration>1</duration></note>
    </measure></part></score-partwise>"""
    path = tmp_path / "filobass.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("filobass/musicxml/tune.xml", score)
        archive.writestr("filobass/musicxml_no_repeats/1.xml", score)
    assert prepare(path, {}) == [
        {"score": "filobass/musicxml/tune.xml", "group": "tune", "runs": [[28]]}
    ]
