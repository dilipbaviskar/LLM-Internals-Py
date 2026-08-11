"""
Word2Vec Skip-gram with negative sampling - trains word embeddings from scratch.

Mikolov et al. (2013) showed that a shallow neural network trained to predict
context words from a target word learns vectors where geometry encodes meaning:
words used in similar contexts cluster together, and vector arithmetic works
(king - man + woman ~= queen).

See https://arxiv.org/abs/1301.3781 and https://arxiv.org/abs/1310.4546

The model has two weight matrices (W_in, W_out), each vocab_size x embed_dim.
For each (target, context) pair from the corpus, we push their vectors closer.
For K random "negative" words, we push their vectors apart. After training,
W_in rows are the learned embeddings.

Direct port of src/routes/train-embed/train.ts. Uses numpy for the per-dimension
inner loops (dot products / vector updates) but preserves the exact same
per-pair, sequential SGD algorithm as the original.
"""

from __future__ import annotations

import asyncio
import bisect
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from app.lib.bpe import apply_merges
from app.lib.mathutils import cosine_similarity
from app.routes.train_embed.corpus import BPE_MERGES, CORPUS, build_vocab, tokenize

DATA_DIR = Path(__file__).resolve().parent.parent.parent.parent / ".data"


def mulberry32(seed: int):
    """Fast, seedable 32-bit PRNG - same algorithm as the TS implementation."""
    state = seed & 0xFFFFFFFF

    def next_val() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t0 = state
        t = ((t0 ^ (t0 >> 15)) * (t0 | 1)) & 0xFFFFFFFF
        t = ((t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) ^ t) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return next_val


def sigmoid(x: float) -> float:
    if x > 6:
        return 1.0
    if x < -6:
        return 0.0
    return 1 / (1 + math.exp(-x))


async def train_skip_gram(opts: dict[str, Any]):
    """
    Yields an init dict, then epoch result dicts during training, then a final
    result dict with embeddings, neighbors, similarities, and analogies.
    """
    words: list[str] = opts["words"]
    epochs: int = opts["epochs"]
    dim: int = opts["dimensions"]
    window_size: int = opts["windowSize"]
    negative_samples: int = opts["negativeSamples"]

    word_to_index, index_to_word, freq = build_vocab(CORPUS)
    vocab_size = len(index_to_word)
    rand = mulberry32(42)

    # Build training pairs: (target, context) indices
    pairs: list[tuple[int, int]] = []
    for sentence in CORPUS:
        tokens = tokenize(sentence)
        indices = [word_to_index[w] for w in tokens if w in word_to_index]
        n = len(indices)
        for i in range(n):
            lo = max(0, i - window_size)
            hi = min(n - 1, i + window_size)
            for j in range(lo, hi + 1):
                if j != i:
                    pairs.append((indices[i], indices[j]))

    yield {
        "vocabSize": vocab_size,
        "sentenceCount": len(CORPUS),
        "embeddingDim": dim,
        "windowSize": window_size,
        "totalPairs": len(pairs),
    }

    # Unigram distribution raised to 0.75 power for negative sampling (Mikolov's trick)
    unigram_power = np.zeros(vocab_size, dtype=np.float64)
    for i in range(vocab_size):
        count = freq.get(index_to_word[i], 1)
        unigram_power[i] = count**0.75
    unigram_sum = unigram_power.sum()
    unigram_power /= unigram_sum

    cumulative = np.cumsum(unigram_power)
    cumulative_list = cumulative.tolist()

    def sample_negative() -> int:
        r = rand()
        return bisect.bisect_left(cumulative_list, r)

    # Initialize weight matrices with small random values
    scale = 0.5 / dim
    w_in = np.zeros((vocab_size, dim), dtype=np.float64)
    w_out = np.zeros((vocab_size, dim), dtype=np.float64)
    for i in range(vocab_size):
        for d in range(dim):
            w_in[i, d] = (rand() - 0.5) * scale
    for i in range(vocab_size):
        for d in range(dim):
            w_out[i, d] = (rand() - 0.5) * scale

    step = max(1, epochs // 50)
    lr_start = 0.025
    lr_end = 0.001

    def shuffle(arr: list[tuple[int, int]]) -> None:
        """Fisher-Yates shuffle using the same seeded PRNG as the TS version."""
        for i in range(len(arr) - 1, 0, -1):
            j = int(rand() * (i + 1))
            arr[i], arr[j] = arr[j], arr[i]

    for epoch in range(epochs + 1):
        lr = lr_start - (lr_start - lr_end) * (epoch / epochs)
        total_loss = 0.0
        shuffle(pairs)

        for target, context in pairs:
            t_vec = w_in[target]
            c_vec = w_out[context]

            # Positive sample: push target and context closer
            dot = float(np.dot(t_vec, c_vec))
            score = sigmoid(dot)
            grad = lr * (1 - score)
            t_vec_old = t_vec.copy()
            t_vec += grad * c_vec
            c_vec += grad * t_vec_old
            total_loss += -math.log(score + 1e-10)

            # Negative samples: push target and random words apart
            for _ in range(negative_samples):
                neg = sample_negative()
                if neg == context:
                    continue
                n_vec = w_out[neg]

                n_dot = float(np.dot(t_vec, n_vec))
                n_score = sigmoid(n_dot)
                n_grad = lr * n_score
                t_vec_old = t_vec.copy()
                t_vec -= n_grad * n_vec
                n_vec -= n_grad * t_vec_old
                total_loss += -math.log(1 - n_score + 1e-10)

        loss = total_loss / len(pairs)

        if epoch % step == 0 or epoch == epochs:
            yield {"epoch": epoch, "loss": round(loss, 6)}
            await asyncio.sleep(0)

    def get_vector(word_idx: int) -> list[float]:
        return [round(float(v), 6) for v in w_in[word_idx]]

    # Build results for query words
    warnings: list[str] = []
    query_indices: list[int] = []

    for w in words:
        idx = word_to_index.get(w.lower())
        if idx is None:
            bpe_tokens = apply_merges(w.lower(), BPE_MERGES)
            warnings.append(f'"{w}" is not a single BPE token - it splits into [{", ".join(bpe_tokens)}]')
        else:
            query_indices.append(idx)

    embeddings = [{"word": index_to_word[i], "vector": get_vector(i)} for i in query_indices]

    # Nearest neighbors for each query word
    neighbors = []
    for qi in query_indices:
        q_vec = get_vector(qi)
        scores = []
        for i in range(vocab_size):
            if i == qi:
                continue
            scores.append({"word": index_to_word[i], "score": round(cosine_similarity(q_vec, get_vector(i)), 2)})
        scores.sort(key=lambda s: s["score"], reverse=True)
        neighbors.append({"word": index_to_word[qi], "nearest": scores[:5]})

    # Pairwise similarity between query words
    similarities = []
    for i in range(len(query_indices)):
        for j in range(i + 1, len(query_indices)):
            similarities.append(
                {
                    "a": index_to_word[query_indices[i]],
                    "b": index_to_word[query_indices[j]],
                    "score": round(
                        cosine_similarity(get_vector(query_indices[i]), get_vector(query_indices[j])), 2
                    ),
                }
            )

    # Vector analogies: a - b + c ~= ?
    analogy_defs = [
        ("king", "man", "woman"),
        ("queen", "woman", "man"),
        ("prince", "boy", "girl"),
        ("kitten", "cat", "dog"),
        ("puppy", "dog", "cat"),
        ("he", "man", "woman"),
        ("his", "man", "woman"),
    ]

    analogies = []
    for a, b, c in analogy_defs:
        a_idx = word_to_index.get(a)
        b_idx = word_to_index.get(b)
        c_idx = word_to_index.get(c)
        if a_idx is None or b_idx is None or c_idx is None:
            continue

        result_vec = (w_in[a_idx] - w_in[b_idx] + w_in[c_idx]).tolist()

        best_idx = -1
        best_score = -math.inf
        exclude = {a_idx, b_idx, c_idx}
        for i in range(vocab_size):
            if i in exclude:
                continue
            score = cosine_similarity(result_vec, get_vector(i))
            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx >= 0:
            analogies.append(
                {
                    "query": f"{a} - {b} + {c}",
                    "result": index_to_word[best_idx],
                    "score": round(best_score, 2),
                }
            )

    saved_model = {
        "type": "word2vec-skipgram",
        "dimensions": dim,
        "vocab": index_to_word,
        "merges": [{"pair": list(m.pair), "merged": m.merged} for m in BPE_MERGES],
        "embeddings": {word: get_vector(i) for i, word in enumerate(index_to_word)},
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "embedding-weights.json").write_text(json.dumps(saved_model, indent=2) + "\n")

    yield {
        "embeddings": embeddings,
        "neighbors": neighbors,
        "similarities": similarities,
        "analogies": analogies,
        "warnings": warnings,
    }
