"""Random keys at the boundary between host loops and JAX kernels."""

from __future__ import annotations

from jax import Array, random


class KeyStream:
    """Hand out fresh keys to an eager loop; pass explicit keys into kernels."""

    def __init__(self, seed: int):
        self.key = random.key(seed)

    def next(self) -> Array[[]]:
        self.key, key = random.split(self.key)
        return key
