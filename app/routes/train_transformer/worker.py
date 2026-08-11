"""
Worker process for data-parallel transformer training.

Each worker owns a slice of the training sequences. On a "compute" message, it
zeros its gradient buffer, runs forward+backward on every sequence in its slice,
and posts the total loss back. Gradients accumulate directly into a shared-memory
buffer that the main process reads - no serialization or copying needed.

Python has a GIL, so true parallelism needs separate *processes* rather than
threads - this is the direct analogue of the original's `worker_threads` +
`SharedArrayBuffer` (see src/routes/train-transformer/train-worker.ts), using
`multiprocessing` + `multiprocessing.shared_memory` instead.
"""

from __future__ import annotations

from multiprocessing import shared_memory
from multiprocessing.queues import Queue as MPQueue

from app.routes.train_transformer.transformer import TransformerConfig, backward, cross_entropy_loss, forward
from app.routes.train_transformer.weight_layout import LayoutEntry, create_grad_views, create_weight_views, total_floats, zero_shm


def worker_main(
    weight_shm_name: str,
    grad_shm_name: str,
    layout: list[LayoutEntry],
    cfg: TransformerConfig,
    sequences: list[tuple[list[int], list[int]]],
    seq_len: int,
    task_queue: "MPQueue",
    result_queue: "MPQueue",
) -> None:
    """
    Entry point run in a child process (via `multiprocessing.Process`).

    Attaches to the shared weight/gradient memory blocks by name, then loops
    waiting for `{"type": "compute"}` messages on `task_queue`. Each message
    triggers one full forward+backward pass over this worker's sequence slice;
    the resulting total loss is posted back on `result_queue`. A `{"type": "stop"}`
    message (or closed queue) ends the loop.
    """
    weight_shm = shared_memory.SharedMemory(name=weight_shm_name)
    grad_shm = shared_memory.SharedMemory(name=grad_shm_name)
    try:
        w = create_weight_views(weight_shm, layout, cfg.numLayers)
        grads = create_grad_views(grad_shm, layout, cfg.numLayers)
        n_floats = total_floats(layout)

        result_queue.put({"type": "ready"})

        while True:
            msg = task_queue.get()
            if msg is None or msg.get("type") == "stop":
                break
            if msg.get("type") == "compute":
                zero_shm(grad_shm, n_floats)
                total_loss = 0.0

                for token_input, token_target in sequences:
                    cache = forward(token_input, w, cfg)
                    total_loss += cross_entropy_loss(cache.probs, token_target, seq_len, cfg.vocabSize)
                    backward(cache, token_target, w, cfg, grads)

                result_queue.put({"type": "done", "loss": total_loss})
    finally:
        weight_shm.close()
        grad_shm.close()
