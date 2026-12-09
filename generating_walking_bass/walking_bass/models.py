"""Four small generators. The only musical input is the sequence of MIDI pitches."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Protocol

from jax import Array, lax, nn, numpy as jnp, random
from jax.tree_util import register_dataclass

if TYPE_CHECKING:
    from shape_extensions import Int, IntVar

PITCHES: Final = 128
BOS: Final = 128
MASK: Final = 129
INPUT_VOCAB: Final = 130


class PitchModel(Protocol):
    def __call__[Batch: IntVar, Beat: IntVar](
        self, notes: Array[[Batch, Beat]], /
    ) -> Array[[Batch, Beat, 128]]: ...


def previous_notes[Batch: IntVar, Beat: IntVar](
    target: Array[[Batch, Beat]],
) -> Array[[Batch, Beat]]:
    # Pad first, then crop: logit t predicts the pitch at t, not t+1.
    return jnp.pad(target, ((0, 0), (1, 0)), constant_values=BOS)[:, :-1]


def note_losses[Batch: IntVar, Beat: IntVar](
    logits: Array[[Batch, Beat, 128]],
    target: Array[[Batch, Beat]],
) -> Array[[Batch, Beat]]:
    return -jnp.take_along_axis(nn.log_softmax(logits), target[:, :, None], axis=-1)[
        :, :, 0
    ]


@register_dataclass
@dataclass(frozen=True)
class Linear[In: IntVar, Out: IntVar]:
    weight: Array[[In, Out]]
    bias: Array[[Out]]

    def __call__[Batch: IntVar, Beat: IntVar](
        self, x: Array[[Batch, Beat, In]]
    ) -> Array[[Batch, Beat, Out]]:
        return x @ self.weight + self.bias


def _linear[In: IntVar, Out: IntVar](
    key: Array[[]], inputs: Int[In], outputs: Int[Out], *, init_width: int | None = None
) -> Linear[In, Out]:
    weight, bias = random.split(key)
    bound = (inputs if init_width is None else init_width) ** -0.5
    return Linear(
        random.uniform(weight, (inputs, outputs), minval=-bound, maxval=bound),
        random.uniform(bias, (outputs,), minval=-bound, maxval=bound),
    )


@register_dataclass
@dataclass(frozen=True)
class HistoryMLP:
    """A nonlinear n-gram model: embed, concatenate in order, predict."""

    embedding: Array[[130, 12]]
    hidden: Linear[int, 64]
    pitch_head: Linear[64, 128]
    context: int = field(metadata={"static": True})

    def __call__[Batch: IntVar, Beat: IntVar](
        self, notes: Array[[Batch, Beat]]
    ) -> Array[[Batch, Beat, 128]]:
        padded = jnp.pad(notes, ((0, 0), (self.context - 1, 0)), constant_values=BOS)
        windows = jnp.arange(notes.shape[1])[:, None] + jnp.arange(self.context)
        batch, beats = notes.shape
        embedded = self.embedding[padded[:, windows]]
        flat = embedded.reshape(batch, beats, self.context * 12)
        return self.pitch_head(nn.gelu(self.hidden(flat), approximate=False))


@register_dataclass
@dataclass(frozen=True)
class NoteGRU:
    """The recurrent state summarizes the prefix; no handcrafted inputs."""

    embedding: Array[[130, 32]]
    input_gates: Linear[32, 192]
    state_gates: Linear[64, 192]
    pitch_head: Linear[64, 128]

    def __call__[Batch: IntVar, Beat: IntVar](
        self, notes: Array[[Batch, Beat]]
    ) -> Array[[Batch, Beat, 128]]:
        preactivation = self.input_gates(self.embedding[notes])

        def step(
            state: Array[[Batch, 64]], x: Array[[Batch, 192]]
        ) -> tuple[Array[[Batch, 64]], Array[[Batch, 64]]]:
            xr, xz, xn = x[:, :64], x[:, 64:128], x[:, 128:]
            h = state @ self.state_gates.weight + self.state_gates.bias
            hr, hz, hn = h[:, :64], h[:, 64:128], h[:, 128:]
            reset, update = nn.sigmoid(xr + hr), nn.sigmoid(xz + hz)
            # PyTorch resets the hidden affine output, not the incoming state.
            candidate = jnp.tanh(xn + reset * hn)
            state = (1 - update) * candidate + update * state
            return state, state

        initial = jnp.zeros((notes.shape[0], 64), dtype=preactivation.dtype)
        _, states = lax.scan(step, initial, preactivation.transpose(1, 0, 2))
        return self.pitch_head(states.transpose(1, 0, 2))


def split_heads[Batch: IntVar, Beat: IntVar](
    x: Array[[Batch, Beat, 48]],
) -> Array[[Batch, 3, Beat, 16]]:
    return x.reshape(x.shape[0], x.shape[1], 3, 16).transpose(0, 2, 1, 3)


def join_heads[Batch: IntVar, Head: IntVar, Beat: IntVar, Channel: IntVar](
    x: Array[[Batch, Head, Beat, Channel]],
) -> Array[[Batch, Beat, Head * Channel]]:
    batch, heads, beats, channels = x.shape
    return x.transpose(0, 2, 1, 3).reshape(batch, beats, heads * channels)


@register_dataclass
@dataclass(frozen=True)
class LayerNorm:
    weight: Array[[48]]
    bias: Array[[48]]

    def __call__[Batch: IntVar, Beat: IntVar](
        self, x: Array[[Batch, Beat, 48]]
    ) -> Array[[Batch, Beat, 48]]:
        centered = x - x.mean(axis=-1, keepdims=True)
        variance = (centered * centered).mean(axis=-1, keepdims=True)
        return centered * lax.rsqrt(variance + 1e-5) * self.weight + self.bias


def _layer_norm() -> LayerNorm:
    return LayerNorm(jnp.ones(48), jnp.zeros(48))


@register_dataclass
@dataclass(frozen=True)
class AttentionBlock:
    """Pre-norm attention and feedforward residuals, in nanoGPT's style."""

    attn_norm: LayerNorm
    qkv: Linear[48, 144]
    mix: Linear[48, 48]
    ff_norm: LayerNorm
    expand: Linear[48, 96]
    contract: Linear[96, 48]

    def __call__[Batch: IntVar, Beat: IntVar](
        self, x: Array[[Batch, Beat, 48]], *, causal: bool
    ) -> Array[[Batch, Beat, 48]]:
        qkv = self.qkv(self.attn_norm(x))
        batch, beats, _ = x.shape
        q = qkv[:, :, :48].reshape(batch, beats, 3, 16)
        k = qkv[:, :, 48:96].reshape(batch, beats, 3, 16)
        v = qkv[:, :, 96:].reshape(batch, beats, 3, 16)
        attended = nn.dot_product_attention(q, k, v, is_causal=causal)
        x = x + self.mix(attended.reshape(batch, beats, 48))
        expanded = self.expand(self.ff_norm(x))
        return x + self.contract(nn.gelu(expanded, approximate=False))


def _attention_block(key: Array[[]]) -> AttentionBlock:
    qkv, mix, expand, contract = random.split(key, 4)
    return AttentionBlock(
        _layer_norm(), _linear(qkv, 48, 144), _linear(mix, 48, 48),
        _layer_norm(), _linear(expand, 48, 96), _linear(contract, 96, 48),
    )


@register_dataclass
@dataclass(frozen=True)
class NoteTransformer:
    """Same backbone for both objectives; only attention direction changes."""

    embedding: Array[[130, 48]]
    position: Array[[int, 48]]
    block1: AttentionBlock
    block2: AttentionBlock
    final_norm: LayerNorm
    pitch_head: Linear[48, 128]
    causal: bool = field(metadata={"static": True})

    def __call__[Batch: IntVar, Beat: IntVar](
        self, notes: Array[[Batch, Beat]]
    ) -> Array[[Batch, Beat, 128]]:
        # This is position within a crop, not beat/bar/phrase phase.
        beats = notes.shape[1]
        if beats > self.position.shape[0]:
            raise ValueError("sequence exceeds transformer context")
        x = self.embedding[notes] + self.position[jnp.arange(beats)]
        x = self.block1(x, causal=self.causal)
        x = self.block2(x, causal=self.causal)
        return self.pitch_head(self.final_norm(x))


def make_model(name: str, context: int, key: Array[[]]) -> PitchModel:
    if context < 1:
        raise ValueError("context must be positive")
    match name:
        case "mlp":
            embedding, hidden, output = random.split(key, 3)
            return HistoryMLP(
                random.normal(embedding, (INPUT_VOCAB, 12)),
                _linear(hidden, context * 12, 64),
                _linear(output, 64, PITCHES),
                context,
            )
        case "gru":
            embedding, inputs, states, output = random.split(key, 4)
            return NoteGRU(
                random.normal(embedding, (INPUT_VOCAB, 32)),
                _linear(inputs, 32, 192, init_width=64),
                _linear(states, 64, 192, init_width=64),
                _linear(output, 64, PITCHES),
            )
        case "gpt" | "diffusion":
            embedding, position, block1, block2, output = random.split(key, 5)
            return NoteTransformer(
                random.normal(embedding, (INPUT_VOCAB, 48)),
                random.normal(position, (context, 48)),
                _attention_block(block1),
                _attention_block(block2),
                _layer_norm(),
                _linear(output, 48, PITCHES),
                name == "gpt",
            )
        case _:
            raise ValueError(f"unexpected model: {name}")
