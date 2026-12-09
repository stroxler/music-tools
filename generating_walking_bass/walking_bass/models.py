"""Four small generators. The only musical input is the sequence of MIDI pitches."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from shape_extensions import IntVar

PITCHES: Final = 128
BOS: Final = 128
MASK: Final = 129
INPUT_VOCAB: Final = 130


def previous_notes[Batch: IntVar, Beat: IntVar](
    target: Tensor[[Batch, Beat]],
) -> Tensor[[Batch, Beat]]:
    # Pad first, then crop: logit t predicts the pitch at t, not t+1.
    return F.pad(target, (1, 0), value=BOS)[:, :-1]


def note_losses[Batch: IntVar, Beat: IntVar](
    logits: Tensor[[Batch, Beat, 128]],
    target: Tensor[[Batch, Beat]],
) -> Tensor[[Batch, Beat]]:
    # Cross entropy expects the class axis BEFORE the sequence axis.
    return F.cross_entropy(logits.transpose(1, 2), target, reduction="none")


class HistoryMLP(nn.Module):
    """A nonlinear n-gram model: embed, concatenate in order, predict."""

    def __init__(self, context: int):
        super().__init__()
        self.context = context
        self.embedding = nn.Embedding(INPUT_VOCAB, 12)
        self.hidden = nn.Linear(context * 12, 64)
        self.pitch_head = nn.Linear(64, PITCHES)

    def forward[Batch: IntVar, Beat: IntVar](
        self,
        notes: Tensor[[Batch, Beat]],
    ) -> Tensor[[Batch, Beat, 128]]:
        history = F.pad(notes, (self.context - 1, 0), value=BOS).unfold(
            1, self.context, 1
        )
        embedded = self.embedding(history)  # [Batch, Beat, Context, Embed]
        return self.pitch_head(F.gelu(self.hidden(embedded.flatten(2))))


class NoteGRU(nn.Module):
    """The recurrent state summarizes the prefix; no handcrafted inputs."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(INPUT_VOCAB, 32)
        self.recurrence = nn.GRU(32, 64, batch_first=True)
        self.pitch_head = nn.Linear(64, PITCHES)

    def forward[Batch: IntVar, Beat: IntVar](
        self,
        notes: Tensor[[Batch, Beat]],
    ) -> Tensor[[Batch, Beat, 128]]:
        states, _last = self.recurrence(self.embedding(notes))  # [Batch, Beat, Hidden]
        return self.pitch_head(states)


def split_heads[Batch: IntVar, Beat: IntVar](
    x: Tensor[[Batch, Beat, 48]],
) -> Tensor[[Batch, 3, Beat, 16]]:
    return x.unflatten(-1, (3, 16)).transpose(1, 2)


def join_heads[Batch: IntVar, Head: IntVar, Beat: IntVar, Channel: IntVar](
    x: Tensor[[Batch, Head, Beat, Channel]],
) -> Tensor[[Batch, Beat, Head * Channel]]:
    return x.transpose(1, 2).flatten(2)


class AttentionBlock(nn.Module):
    """Pre-norm attention and feedforward residuals, in nanoGPT's style."""

    def __init__(self, causal: bool):
        super().__init__()
        self.causal = causal
        self.attn_norm = nn.LayerNorm(48)
        self.qkv = nn.Linear(48, 3 * 48)
        self.mix = nn.Linear(48, 48)
        self.ff_norm = nn.LayerNorm(48)
        self.expand = nn.Linear(48, 96)
        self.contract = nn.Linear(96, 48)

    def forward[Batch: IntVar, Beat: IntVar](
        self,
        x: Tensor[[Batch, Beat, 48]],
    ) -> Tensor[[Batch, Beat, 48]]:
        q, k, v = self.qkv(self.attn_norm(x)).chunk(3, dim=-1)
        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        x = x + self.mix(join_heads(attended))
        return x + self.contract(F.gelu(self.expand(self.ff_norm(x))))


class NoteTransformer(nn.Module):
    """Same backbone for both objectives; only attention direction changes."""

    def __init__(self, context: int, *, causal: bool):
        super().__init__()
        self.embedding = nn.Embedding(INPUT_VOCAB, 48)
        self.position = nn.Embedding(context, 48)
        self.block1 = AttentionBlock(causal)
        self.block2 = AttentionBlock(causal)
        self.final_norm = nn.LayerNorm(48)
        self.pitch_head = nn.Linear(48, PITCHES)

    def forward[Batch: IntVar, Beat: IntVar](
        self,
        notes: Tensor[[Batch, Beat]],
    ) -> Tensor[[Batch, Beat, 128]]:
        # This is position in a randomly cropped window, not beat/bar/phrase phase.
        position = torch.arange(notes.shape[1], device=notes.device)
        x = self.embedding(notes) + self.position(position)
        return self.pitch_head(self.final_norm(self.block2(self.block1(x))))


def make_model(name: str, context: int) -> nn.Module:
    match name:
        case "mlp":
            return HistoryMLP(context)
        case "gru":
            return NoteGRU()
        case "gpt" | "diffusion":
            return NoteTransformer(context, causal=name == "gpt")
        case _:
            raise ValueError(f"unexpected model: {name}")
