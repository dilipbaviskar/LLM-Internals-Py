"""
Matrix operations and a seeded PRNG for the from-scratch transformer.

The original TypeScript stores every tensor as a flat Float32Array with explicit
dimensions (row-major, same layout PyTorch/NumPy use under the hood). This Python
port uses NumPy 2D float32 arrays directly instead of flat arrays + manual index
math - functionally identical, more efficient (BLAS-backed matmuls), and much
easier to read. The transformer.py module preserves the original's per-block,
per-head structure exactly.

Direct port of src/routes/train-transformer/matrix.ts.
"""

from __future__ import annotations

import numpy as np


def mulberry32(seed: int):
    """Fast, seedable 32-bit PRNG - same algorithm as the TS implementation
    (and app/routes/train_embed/train.py). Deterministic so training is
    reproducible."""
    state = seed & 0xFFFFFFFF

    def next_val() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t0 = state
        t = ((t0 ^ (t0 >> 15)) * (t0 | 1)) & 0xFFFFFFFF
        t = ((t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) ^ t) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return next_val


class Rand:
    """Mutable holder so `reset_rand` can swap out the PRNG used by `xavier_init`."""

    def __init__(self, seed: int = 42) -> None:
        self.fn = mulberry32(seed)

    def __call__(self) -> float:
        return self.fn()


rand = Rand(42)


def reset_rand(seed: int = 42) -> None:
    """Reset the PRNG to a given seed, ensuring reproducible weight initialization and sampling."""
    rand.fn = mulberry32(seed)


def xavier_init(shape: tuple[int, ...], fan_in: int, fan_out: int) -> np.ndarray:
    """Xavier/Glorot uniform initialization: uniform in [-limit, limit] where
    limit = sqrt(6 / (fanIn + fanOut))."""
    limit = np.sqrt(6 / (fan_in + fan_out))
    n = int(np.prod(shape))
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        out[i] = (rand() * 2 - 1) * limit
    return out.reshape(shape)


def zeros(shape: tuple[int, ...] | int) -> np.ndarray:
    return np.zeros(shape, dtype=np.float32)


def ones(shape: tuple[int, ...] | int) -> np.ndarray:
    return np.ones(shape, dtype=np.float32)
