"""JAX equivalents of the count, landing, and history-MLP kernels.

Keep the same axes and compare both implementations on the same inputs. The
main FiloBass training/viewer pipeline uses Torch; this module does not claim
that all its JAX operators have shape-aware stubs.
"""

from beartype import beartype
from jax import Array, nn
from jax import numpy as jnp
from jaxtyping import Float, Int, jaxtyped


@jaxtyped(typechecker=beartype)
def count_degrees(
    quality: Int[Array, "event"],
    beat: Int[Array, "event"],
    degree: Int[Array, "event"],
    template: Float[Array, "quality 4 12"],
) -> Float[Array, "quality 4 12"]:
    """Use a template to carry the bin extents; it is not training data."""
    return jnp.zeros_like(template).at[quality, beat, degree].add(1.0)


@jaxtyped(typechecker=beartype)
def degree_marginals(
    counts: Float[Array, "quality 4 12"],
) -> tuple[
    Float[Array, "quality 12"], Float[Array, "quality 4 12"], Float[Array, "12"]
]:
    global_counts = counts.sum(axis=(0, 1)) + 1
    broad = global_counts / global_counts.sum()
    pooled = counts.sum(axis=1) + 12 * broad
    by_quality = pooled / pooled.sum(axis=-1, keepdims=True)
    conditional = counts + 12 * by_quality[:, None, :]
    return by_quality, conditional / conditional.sum(axis=-1, keepdims=True), broad


@jaxtyped(typechecker=beartype)
def landing_mass(
    next_pitch: Float[Array, "clip candidate 128"],
    endpoint_weight: Float[Array, "clip 128"],
) -> Float[Array, "clip candidate"]:
    return (next_pitch * endpoint_weight[:, None, :]).sum(axis=-1)


@jaxtyped(typechecker=beartype)
def backward_message(
    transition: Float[Array, "pitch pitch"],
    future_weight: Float[Array, "pitch"],
) -> Float[Array, "pitch"]:
    return transition @ future_weight


@jaxtyped(typechecker=beartype)
def history_mlp(
    history: Int[Array, "batch beat context"],
    embedding: Float[Array, "130 12"],
    hidden_kernel: Float[Array, "feature 64"],
    hidden_bias: Float[Array, "64"],
    head_kernel: Float[Array, "64 128"],
    head_bias: Float[Array, "128"],
) -> Float[Array, "batch beat 128"]:
    """The same computation as Torch HistoryMLP, after constructing its windows.

    Feature is Context × 12; keep the consistency check next to the reshape
    rather than presenting general JAX shape arithmetic as statically covered.
    Linear weights in this function use JAX's input-by-output convention.
    """
    batch, beat, context = history.shape
    if hidden_kernel.shape[0] != context * 12:
        raise ValueError("Hidden kernel input width must equal context × 12")
    flat = embedding[history].reshape(batch, beat, context * 12)
    return (
        nn.gelu(flat @ hidden_kernel + hidden_bias, approximate=False) @ head_kernel
        + head_bias
    )
