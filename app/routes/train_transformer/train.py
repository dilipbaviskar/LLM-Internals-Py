"""
Training orchestrator for a tiny GPT - tokenizes a corpus, trains with data
parallelism across worker *processes*, streams results.

Radford et al. (2018) showed that a decoder-only transformer pre-trained on raw
text learns surprisingly general language representations. This module trains
the same architecture from scratch on a small story corpus, demonstrating every
step: BPE tokenization, sequence construction, multi-worker gradient
accumulation, and autoregressive text generation.

See https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf (GPT-1)
See https://arxiv.org/abs/1508.07909 (BPE)

Training uses data parallelism via shared memory: each worker process runs
forward+backward on its slice of sequences and accumulates gradients into
shared memory. The main process sums worker gradients and runs one Adam step
per epoch - the direct Python (multiprocessing) analogue of the original's
Node worker_threads + SharedArrayBuffer scheme.

Direct port of src/routes/train-transformer/train.ts.

Yields an init dict, then epoch result dicts during training, then a final
result dict.
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import re
import uuid
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import numpy as np

from app.lib.bpe import apply_merges, train_bpe_on_text
from app.routes.train_embed.corpus import STORIES
from app.routes.train_transformer.matrix import reset_rand
from app.routes.train_transformer.transformer import (
    BLOCK_KEYS,
    TransformerConfig,
    TransformerWeights,
    adam_update,
    count_params,
    cross_entropy_loss,
    forward,
    generate_text,
    init_adam,
    init_weights,
    zero_grads,
)
from app.routes.train_transformer.weight_layout import (
    LayoutEntry,
    compute_layout,
    copy_weights_from_shm,
    create_weight_views,
    pack_weights_to_shm,
    sum_grads_from_workers,
    total_floats as layout_total_floats,
    zero_shm,
)
from app.routes.train_transformer.worker import worker_main

DATA_DIR = Path(__file__).resolve().parent.parent.parent.parent / ".data"

# Custom pre-tokenization regex used only for the story corpus: a leading-space
# word, or a single punctuation/symbol character. Mirrors the TS PRE_TOKEN_RE
# override in train.ts (`/\s\w+|[^\w\s]/g`).
PRE_TOKEN_RE = re.compile(r"\s\w+|[^\w\s]")


def _round_arr(arr: np.ndarray) -> list:
    """Round every element to 6 decimal places and return as a plain nested list (JSON-serializable)."""
    return np.round(arr.astype(np.float64), 6).tolist()


def _serialize_model(
    w: TransformerWeights, cfg: TransformerConfig, vocab: list[str], merges: list[dict[str, Any]]
) -> dict[str, Any]:
    """Serialize the full model (weights + config + vocab + BPE merges) to a JSON-cacheable dict."""
    return {
        "type": "decoder-transformer",
        "config": {
            "vocabSize": cfg.vocabSize,
            "contextLen": cfg.contextLen,
            "embDim": cfg.embDim,
            "numHeads": cfg.numHeads,
            "ffDim": cfg.ffDim,
            "numLayers": cfg.numLayers,
        },
        "vocab": vocab,
        "merges": merges,
        "weights": {
            "tokEmb": _round_arr(w.tokEmb),
            "posEmb": _round_arr(w.posEmb),
            "blocks": [{key: _round_arr(bw[key]) for key in BLOCK_KEYS} for bw in w.blocks],
            "lnFGamma": _round_arr(w.lnFGamma),
            "lnFBeta": _round_arr(w.lnFBeta),
            "headW": _round_arr(w.headW),
            "headB": _round_arr(w.headB),
        },
    }


def _try_load_weights(path: Path) -> TransformerWeights | None:
    """Try to load pre-trained weights from a cached JSON file, returning None if not found."""
    try:
        data = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    try:
        sw = data["weights"]
        w = TransformerWeights.__new__(TransformerWeights)
        w.tokEmb = np.array(sw["tokEmb"], dtype=np.float32)
        w.posEmb = np.array(sw["posEmb"], dtype=np.float32)
        w.blocks = [{k: np.array(v, dtype=np.float32) for k, v in b.items()} for b in sw["blocks"]]
        w.lnFGamma = np.array(sw["lnFGamma"], dtype=np.float32)
        w.lnFBeta = np.array(sw["lnFBeta"], dtype=np.float32)
        w.headW = np.array(sw["headW"], dtype=np.float32)
        w.headB = np.array(sw["headB"], dtype=np.float32)
        return w
    except (KeyError, ValueError):
        return None


def _run_epoch_sync(
    task_queues: list[mp.Queue], result_queues: list[mp.Queue]
) -> float:
    """Blocking: send a "compute" message to every worker and wait for all results.
    Runs inside a thread (via asyncio.to_thread) so it doesn't block the event loop."""
    for tq in task_queues:
        tq.put({"type": "compute"})
    total_loss = 0.0
    for rq in result_queues:
        msg = rq.get()
        total_loss += msg["loss"]
    return total_loss


def _wait_ready_sync(result_queues: list[mp.Queue]) -> None:
    for rq in result_queues:
        msg = rq.get()
        assert msg.get("type") == "ready"


async def train_transformer(opts: dict[str, Any]):
    epochs: int = opts["epochs"]
    temperature: float = opts["temperature"]
    top_p: float = opts["topP"]
    num_layers: int = opts["numLayers"]
    max_tokens: int = opts["maxTokens"]

    reset_rand()

    corpus_text = "".join(f" {s}" for s in STORIES).lower()
    bpe_merges, _ = train_bpe_on_text(corpus_text, 1000, PRE_TOKEN_RE)

    def tokenize(text: str) -> list[str]:
        return apply_merges(f" {text}".lower(), bpe_merges, PRE_TOKEN_RE)

    freq: dict[str, int] = {}
    for sentence in STORIES:
        for tok in tokenize(sentence):
            freq[tok] = freq.get(tok, 0) + 1

    index_to_word: list[str] = []
    word_to_index: dict[str, int] = {}
    for word, _count in sorted(freq.items(), key=lambda kv: kv[1], reverse=True):
        word_to_index[word] = len(index_to_word)
        index_to_word.append(word)
    vocab_size = len(index_to_word)

    cfg = TransformerConfig(
        vocabSize=vocab_size, contextLen=32, embDim=32, numHeads=2, ffDim=128, numLayers=num_layers
    )

    all_token_ids: list[int] = []
    for sentence in STORIES:
        for tok in tokenize(sentence):
            idx = word_to_index.get(tok)
            if idx is not None:
                all_token_ids.append(idx)

    seq_len = min(cfg.contextLen, 16)
    sequences: list[tuple[list[int], list[int]]] = []
    for i in range(len(all_token_ids) - seq_len):
        sequences.append((all_token_ids[i : i + seq_len], all_token_ids[i + 1 : i + seq_len + 1]))

    weights_filename = (
        f"transformer-weights-e{epochs}-l{num_layers}-d{cfg.embDim}-h{cfg.numHeads}"
        f"-ff{cfg.ffDim}-ctx{cfg.contextLen}.json"
    )
    weights_path = DATA_DIR / weights_filename

    serialized_merges = [{"pair": list(m.pair), "merged": m.merged} for m in bpe_merges]

    # ─── Cached weights: skip training, just report + sample ───────────────
    cached = _try_load_weights(weights_path)
    if cached is not None:
        w = cached
        seed_ids = all_token_ids[:3]

        yield {
            "vocabSize": vocab_size,
            "contextLen": cfg.contextLen,
            "embeddingDim": cfg.embDim,
            "numHeads": cfg.numHeads,
            "ffDim": cfg.ffDim,
            "numLayers": cfg.numLayers,
            "totalParams": count_params(w),
            "temperature": temperature,
            "topP": top_p,
            "corpusSentences": len(STORIES),
            "trainingSequences": len(sequences),
        }

        total_loss = 0.0
        for token_input, token_target in sequences:
            cache = forward(token_input, w, cfg)
            total_loss += cross_entropy_loss(cache.probs, token_target, seq_len, vocab_size)
        final_loss = total_loss / len(sequences)

        sample = generate_text(w, cfg, seed_ids, max_tokens, index_to_word, temperature, top_p, seq_len)

        yield {
            "architecture": (
                f"Decoder-Only Transformer ({cfg.numLayers} layers, {cfg.embDim}d, "
                f"{cfg.numHeads}h, {cfg.ffDim}ff) - cached"
            ),
            "finalLoss": round(final_loss, 6),
            "samples": [{"epoch": epochs, "text": sample}],
        }
        return

    # ─── Fresh training run ──────────────────────────────────────────────
    w = init_weights(cfg)
    adam_buf = init_adam(w)

    yield {
        "vocabSize": vocab_size,
        "contextLen": cfg.contextLen,
        "embeddingDim": cfg.embDim,
        "numHeads": cfg.numHeads,
        "ffDim": cfg.ffDim,
        "numLayers": cfg.numLayers,
        "totalParams": count_params(w),
        "temperature": temperature,
        "topP": top_p,
        "corpusSentences": len(STORIES),
        "trainingSequences": len(sequences),
    }

    step = 10
    sample_every = 10
    lr = 0.001
    collected_samples: list[dict[str, Any]] = []
    seed_ids = all_token_ids[:3]

    layout, n_floats = compute_layout(cfg)
    run_id = uuid.uuid4().hex[:12]
    weight_shm = pack_weights_to_shm(w, layout, n_floats, name=f"llmw_{run_id}")

    num_workers = max(1, (mp.cpu_count() or 1) - 2)
    seqs_per_worker = max(1, -(-len(sequences) // num_workers))  # ceil division

    grad_shms: list[shared_memory.SharedMemory] = []
    task_queues: list[mp.Queue] = []
    result_queues: list[mp.Queue] = []
    processes: list[mp.Process] = []

    ctx = mp.get_context("spawn")

    try:
        for i in range(num_workers):
            worker_seqs = sequences[i * seqs_per_worker : (i + 1) * seqs_per_worker]
            if not worker_seqs:
                continue
            grad_shm = shared_memory.SharedMemory(create=True, size=n_floats * 4, name=f"llmg_{run_id}_{i}")
            grad_shms.append(grad_shm)

            task_q: mp.Queue = ctx.Queue()
            result_q: mp.Queue = ctx.Queue()
            task_queues.append(task_q)
            result_queues.append(result_q)

            p = ctx.Process(
                target=worker_main,
                args=(weight_shm.name, grad_shm.name, layout, cfg, worker_seqs, seq_len, task_q, result_q),
                daemon=True,
            )
            p.start()
            processes.append(p)

        await asyncio.to_thread(_wait_ready_sync, result_queues)

        grads = zero_grads(cfg)
        w_shared = create_weight_views(weight_shm, layout, cfg.numLayers)

        for epoch in range(epochs + 1):
            total_loss = await asyncio.to_thread(_run_epoch_sync, task_queues, result_queues)

            sum_grads_from_workers(grads, grad_shms, layout)
            adam_update(w_shared, grads, adam_buf, lr, epoch + 1)

            loss = total_loss / len(sequences)

            if epoch % step == 0 or epoch == epochs:
                sample: str | None = None
                if epoch % sample_every == 0 or epoch == epochs:
                    copy_weights_from_shm(weight_shm, layout, w)
                    sample = generate_text(w, cfg, seed_ids, max_tokens, index_to_word, temperature, top_p, seq_len)
                    collected_samples.append({"epoch": epoch, "text": sample})
                yield {"epoch": epoch, "loss": round(loss, 6), "sample": sample}
                await asyncio.sleep(0)

            if epoch > 0 and epoch % 100 == 0:
                copy_weights_from_shm(weight_shm, layout, w)
                checkpoint_path = DATA_DIR / (
                    f"transformer-weights-e{epoch}-l{num_layers}-d{cfg.embDim}-h{cfg.numHeads}"
                    f"-ff{cfg.ffDim}-ctx{cfg.contextLen}.json"
                )
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                checkpoint_path.write_text(
                    json.dumps(_serialize_model(w, cfg, index_to_word, serialized_merges), indent=2) + "\n"
                )

        for tq in task_queues:
            tq.put({"type": "stop"})
        for p in processes:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()

        copy_weights_from_shm(weight_shm, layout, w)

        final_total = 0.0
        for token_input, token_target in sequences:
            cache = forward(token_input, w, cfg)
            final_total += cross_entropy_loss(cache.probs, token_target, seq_len, vocab_size)
        final_loss = final_total / len(sequences)

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        weights_path.write_text(
            json.dumps(_serialize_model(w, cfg, index_to_word, serialized_merges), indent=2) + "\n"
        )

        yield {
            "architecture": (
                f"Decoder-Only Transformer ({cfg.numLayers} layers, {cfg.embDim}d, "
                f"{cfg.numHeads}h, {cfg.ffDim}ff)"
            ),
            "finalLoss": round(final_loss, 6),
            "samples": collected_samples,
        }
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
        weight_shm.close()
        weight_shm.unlink()
        for shm in grad_shms:
            shm.close()
            shm.unlink()
