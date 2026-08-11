"""
Shared-memory layout for cross-process weight and gradient sharing.

Training uses data parallelism: multiple worker *processes* (Python has a GIL,
so we use `multiprocessing` instead of threads - the direct analogue of the
original's worker_threads + SharedArrayBuffer) each run forward+backward on a
different slice of sequences, accumulating gradients into shared memory. This
module defines the flat memory layout so all processes can read weights and
write gradients through `multiprocessing.shared_memory`, without pickling/
copying full weight arrays across the process boundary.

Layout order: [shared embeddings] [block 0 weights] [block 1 weights] ... [head weights].

Direct port of src/routes/train-transformer/weight-layout.ts.
"""

from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import shared_memory

import numpy as np

from app.routes.train_transformer.transformer import (
    BLOCK_KEYS,
    BlockWeights,
    TransformerConfig,
    TransformerWeights,
)

SHARED_KEYS = ["tokEmb", "posEmb"]
HEAD_KEYS = ["lnFGamma", "lnFBeta", "headW", "headB"]


@dataclass(frozen=True)
class LayoutEntry:
    key: str
    block_idx: int  # -1 for non-block keys
    offset: int
    length: int
    shape: tuple[int, ...]


def weight_shape(key: str, cfg: TransformerConfig) -> tuple[int, ...]:
    """Map a weight key name to its NumPy shape, given the model config."""
    V, C, D, F = cfg.vocabSize, cfg.contextLen, cfg.embDim, cfg.ffDim
    shapes: dict[str, tuple[int, ...]] = {
        "tokEmb": (V, D), "posEmb": (C, D),
        "ln1Gamma": (D,), "ln1Beta": (D,),
        "wQ": (D, D), "bQ": (D,),
        "wK": (D, D), "bK": (D,),
        "wV": (D, D), "bV": (D,),
        "wO": (D, D), "bO": (D,),
        "ln2Gamma": (D,), "ln2Beta": (D,),
        "ff1W": (D, F), "ff1B": (F,),
        "ff2W": (F, D), "ff2B": (D,),
        "lnFGamma": (D,), "lnFBeta": (D,),
        "headW": (D, V), "headB": (V,),
    }  # fmt: skip
    return shapes[key]


def compute_layout(cfg: TransformerConfig) -> tuple[list[LayoutEntry], int]:
    """Compute the offset map for packing all model weights into a single flat buffer."""
    offset = 0
    layout: list[LayoutEntry] = []

    for key in SHARED_KEYS:
        shape = weight_shape(key, cfg)
        length = int(np.prod(shape))
        layout.append(LayoutEntry(key, -1, offset, length, shape))
        offset += length

    for b in range(cfg.numLayers):
        for key in BLOCK_KEYS:
            shape = weight_shape(key, cfg)
            length = int(np.prod(shape))
            layout.append(LayoutEntry(key, b, offset, length, shape))
            offset += length

    for key in HEAD_KEYS:
        shape = weight_shape(key, cfg)
        length = int(np.prod(shape))
        layout.append(LayoutEntry(key, -1, offset, length, shape))
        offset += length

    return layout, offset


def _get_field(w: TransformerWeights | dict, key: str, block_idx: int) -> np.ndarray:
    if block_idx == -1:
        return getattr(w, key) if not isinstance(w, dict) else w[key]
    block: BlockWeights = w.blocks[block_idx]
    return block[key]


def _set_field(w: TransformerWeights, key: str, block_idx: int, value: np.ndarray) -> None:
    if block_idx == -1:
        setattr(w, key, value)
    else:
        w.blocks[block_idx][key] = value


def pack_weights_to_shm(w: TransformerWeights, layout: list[LayoutEntry], total_floats: int, name: str | None = None) -> shared_memory.SharedMemory:
    """Copy model weights into a new SharedMemory block so worker processes can read them."""
    shm = shared_memory.SharedMemory(create=True, size=total_floats * 4, name=name)
    buf = np.ndarray((total_floats,), dtype=np.float32, buffer=shm.buf)
    for entry in layout:
        src = _get_field(w, entry.key, entry.block_idx)
        buf[entry.offset : entry.offset + entry.length] = src.reshape(-1)
    return shm


def create_weight_views(shm: shared_memory.SharedMemory, layout: list[LayoutEntry], num_layers: int) -> TransformerWeights:
    """Create zero-copy NumPy views into the shared weight buffer - writes to views update the buffer directly."""
    w = TransformerWeights.__new__(TransformerWeights)
    w.blocks = [dict() for _ in range(num_layers)]  # type: ignore[assignment]

    for entry in layout:
        view = np.ndarray(entry.shape, dtype=np.float32, buffer=shm.buf, offset=entry.offset * 4)
        _set_field(w, entry.key, entry.block_idx, view)
    return w


def create_grad_views(shm: shared_memory.SharedMemory, layout: list[LayoutEntry], num_layers: int) -> TransformerWeights:
    """Create zero-copy NumPy views into a shared gradient buffer - same idea as create_weight_views."""
    return create_weight_views(shm, layout, num_layers)


def zero_shm(shm: shared_memory.SharedMemory, total_floats: int) -> None:
    """Zero an entire shared-memory buffer in place (used to reset a worker's gradient buffer)."""
    np.ndarray((total_floats,), dtype=np.float32, buffer=shm.buf)[:] = 0


def total_floats(layout: list[LayoutEntry]) -> int:
    last = layout[-1]
    return last.offset + last.length


def copy_weights_from_shm(shm: shared_memory.SharedMemory, layout: list[LayoutEntry], w: TransformerWeights) -> None:
    """Copy weights back from a SharedMemory block into a plain (non-shared) TransformerWeights object."""
    buf = np.ndarray((total_floats(layout),), dtype=np.float32, buffer=shm.buf)
    for entry in layout:
        dst = _get_field(w, entry.key, entry.block_idx)
        dst[...] = buf[entry.offset : entry.offset + entry.length].reshape(entry.shape)


def sum_grads_from_workers(target: TransformerWeights, worker_shms: list[shared_memory.SharedMemory], layout: list[LayoutEntry]) -> None:
    """Sum gradients from all worker processes into a single gradient struct - the reduce step of data-parallel training."""
    n = total_floats(layout)
    worker_bufs = [np.ndarray((n,), dtype=np.float32, buffer=shm.buf) for shm in worker_shms]
    for entry in layout:
        dst = _get_field(target, entry.key, entry.block_idx)
        total = np.zeros(entry.length, dtype=np.float32)
        for buf in worker_bufs:
            total += buf[entry.offset : entry.offset + entry.length]
        dst[...] = total.reshape(entry.shape)
