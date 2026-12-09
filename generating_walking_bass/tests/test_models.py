from pathlib import Path
from zipfile import ZipFile

import pytest
import torch

from walking_bass.diffusion import corrupt, denoise
from walking_bass.models import (
    BOS,
    MASK,
    join_heads,
    make_model,
    note_losses,
    previous_notes,
    split_heads,
)
from walking_bass.prepare import prepare
from walking_bass.train import MODELS, Track, batch_loss, sample, split_windows


def setup_module() -> None:
    torch.set_num_threads(1)


def test_shape_and_time_alignment() -> None:
    notes = torch.tensor([[43, 45, 47], [42, 41, 38]])
    torch.testing.assert_close(
        previous_notes(notes), torch.tensor([[BOS, 43, 45], [BOS, 42, 41]])
    )
    logits = torch.zeros(2, 3, 128).scatter(-1, notes.unsqueeze(-1), 20)
    assert float(note_losses(logits, notes).max()) < 1e-5
    channels = torch.randn(2, 7, 48)
    assert split_heads(channels).shape == (2, 3, 7, 16)
    torch.testing.assert_close(join_heads(split_heads(channels)), channels)


@pytest.mark.parametrize("name", ("mlp", "gru", "gpt"))
def test_no_future_leakage(name: str) -> None:
    model = make_model(name, 16).eval()
    prefix = torch.tensor([[BOS, 40, 42, 43]])
    one = torch.cat((prefix, torch.tensor([[44, 45, 46]])), dim=1)
    two = torch.cat((prefix, torch.tensor([[30, 31, 32]])), dim=1)
    torch.testing.assert_close(model(one)[:, :4], model(two)[:, :4])


def test_diffusion_masks_per_example_and_preserves_pins() -> None:
    clean = torch.tensor([[40, 42, 43], [50, 51, 53]])
    noise = torch.tensor([[0.1, 0.2, 0.9], [0.1, 0.2, 0.9]])
    noisy, hidden = corrupt(clean, torch.tensor([[0.0], [0.5]]), noise)
    torch.testing.assert_close(noisy, torch.tensor([[40, 42, 43], [MASK, MASK, 53]]))
    model = make_model("diffusion", 16).eval()
    result = denoise(model, noisy, torch.Generator().manual_seed(14))
    torch.testing.assert_close(result[~hidden], clean[~hidden])
    assert bool(((0 <= result) & (result < 128)).all())


@pytest.mark.parametrize("context", (16, 32))
@pytest.mark.parametrize("name", MODELS)
def test_optimizer_and_sampling_on_toy_notes(name: str, context: int) -> None:
    torch.manual_seed(37)
    model = make_model(name, context)
    notes = torch.randint(34, 54, (3, context))
    optimizer = torch.optim.AdamW(model.parameters())
    first = next(model.parameters())
    before = first.detach().clone()
    loss = batch_loss(
        model,
        notes,
        diffusion=name == "diffusion",
        rng=torch.Generator().manual_seed(29),
    )
    assert bool(loss.isfinite())
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, first)
    generated = sample(model, name, context, 37, count=3)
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
