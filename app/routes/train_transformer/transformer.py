"""
A decoder-only transformer implemented entirely from scratch - no ML libraries
(beyond NumPy for the matrix arithmetic itself; every gradient is still derived
and coded by hand, exactly as in the original).

Vaswani et al. (2017) introduced the transformer in "Attention Is All You Need."
This module implements every operation explicitly: forward pass, backpropagation
through attention, layer norm, feed-forward layers, and embedding lookups.

See https://arxiv.org/abs/1706.03762

Architecture (decoder-only, like GPT):
  token embeddings + positional embeddings
  -> N transformer blocks (layer norm -> multi-head causal self-attention -> residual
                          -> layer norm -> feed-forward -> residual)
  -> layer norm -> linear head -> logits

Direct port of src/routes/train-transformer/transformer.ts. The original stores
every tensor as a flat Float32Array with manual index math; this port uses NumPy
2D float32 arrays (row = sequence position) for the same math, which is both
faster (BLAS-backed) and more readable, while preserving the exact same
per-block / per-head structure and the exact same gradient formulas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.routes.train_transformer.matrix import ones, rand, xavier_init, zeros

EPS = 1e-5

BLOCK_KEYS = [
    "ln1Gamma", "ln1Beta",
    "wQ", "bQ", "wK", "bK", "wV", "bV", "wO", "bO",
    "ln2Gamma", "ln2Beta",
    "ff1W", "ff1B", "ff2W", "ff2B",
]  # fmt: skip


@dataclass
class TransformerConfig:
    vocabSize: int
    contextLen: int
    embDim: int
    numHeads: int
    ffDim: int
    numLayers: int


BlockWeights = dict[str, np.ndarray]


@dataclass
class TransformerWeights:
    tokEmb: np.ndarray
    posEmb: np.ndarray
    blocks: list[BlockWeights]
    lnFGamma: np.ndarray
    lnFBeta: np.ndarray
    headW: np.ndarray
    headB: np.ndarray


@dataclass
class AdamPair:
    m: np.ndarray
    v: np.ndarray


@dataclass
class AdamBuf:
    tokEmb: AdamPair
    posEmb: AdamPair
    blocks: list[dict[str, AdamPair]]
    lnFGamma: AdamPair
    lnFBeta: AdamPair
    headW: AdamPair
    headB: AdamPair


# ─── Initialization ──────────────────────────────────────────────────────────


def init_block_weights(D: int, F: int) -> BlockWeights:
    """Create one transformer block's weight matrices, initialized with Xavier/Glorot."""
    return {
        "ln1Gamma": ones(D), "ln1Beta": zeros(D),
        "wQ": xavier_init((D, D), D, D), "bQ": zeros(D),
        "wK": xavier_init((D, D), D, D), "bK": zeros(D),
        "wV": xavier_init((D, D), D, D), "bV": zeros(D),
        "wO": xavier_init((D, D), D, D), "bO": zeros(D),
        "ln2Gamma": ones(D), "ln2Beta": zeros(D),
        "ff1W": xavier_init((D, F), D, F), "ff1B": zeros(F),
        "ff2W": xavier_init((F, D), F, D), "ff2B": zeros(D),
    }  # fmt: skip


def zero_block_grads(D: int, F: int) -> BlockWeights:
    """Allocate zeroed gradient buffers matching one block's weight shapes."""
    return {
        "ln1Gamma": zeros(D), "ln1Beta": zeros(D),
        "wQ": zeros((D, D)), "bQ": zeros(D),
        "wK": zeros((D, D)), "bK": zeros(D),
        "wV": zeros((D, D)), "bV": zeros(D),
        "wO": zeros((D, D)), "bO": zeros(D),
        "ln2Gamma": zeros(D), "ln2Beta": zeros(D),
        "ff1W": zeros((D, F)), "ff1B": zeros(F),
        "ff2W": zeros((F, D)), "ff2B": zeros(D),
    }  # fmt: skip


def init_weights(cfg: TransformerConfig) -> TransformerWeights:
    """
    Initialize all transformer weights - token/positional embeddings, N blocks,
    final layer norm, and output head, using Xavier/Glorot uniform init.

    See https://proceedings.mlr.press/v9/glorot10a.html - Glorot & Bengio (2010)
    """
    V, C, D, F, num_layers = cfg.vocabSize, cfg.contextLen, cfg.embDim, cfg.ffDim, cfg.numLayers
    blocks = [init_block_weights(D, F) for _ in range(num_layers)]
    return TransformerWeights(
        tokEmb=xavier_init((V, D), V, D),
        posEmb=xavier_init((C, D), C, D),
        blocks=blocks,
        lnFGamma=ones(D),
        lnFBeta=zeros(D),
        headW=xavier_init((D, V), D, V),
        headB=zeros(V),
    )


def zero_grads(cfg: TransformerConfig) -> TransformerWeights:
    """Allocate zeroed gradient buffers for every parameter in the model (same shape as weights)."""
    V, C, D, F, num_layers = cfg.vocabSize, cfg.contextLen, cfg.embDim, cfg.ffDim, cfg.numLayers
    blocks = [zero_block_grads(D, F) for _ in range(num_layers)]
    return TransformerWeights(
        tokEmb=zeros((V, D)),
        posEmb=zeros((C, D)),
        blocks=blocks,
        lnFGamma=zeros(D),
        lnFBeta=zeros(D),
        headW=zeros((D, V)),
        headB=zeros(V),
    )


def init_adam(w: TransformerWeights) -> AdamBuf:
    """
    Create Adam optimizer state - first-moment (m) and second-moment (v) buffers
    for every parameter. See https://arxiv.org/abs/1412.6980
    """

    def pair(arr: np.ndarray) -> AdamPair:
        return AdamPair(m=np.zeros_like(arr), v=np.zeros_like(arr))

    blocks = [{key: pair(bw[key]) for key in BLOCK_KEYS} for bw in w.blocks]
    return AdamBuf(
        tokEmb=pair(w.tokEmb),
        posEmb=pair(w.posEmb),
        blocks=blocks,
        lnFGamma=pair(w.lnFGamma),
        lnFBeta=pair(w.lnFBeta),
        headW=pair(w.headW),
        headB=pair(w.headB),
    )


def count_params(w: TransformerWeights) -> int:
    """Count the total number of trainable parameters (floats) in the model."""
    total = w.tokEmb.size + w.posEmb.size + w.lnFGamma.size + w.lnFBeta.size + w.headW.size + w.headB.size
    for bw in w.blocks:
        for key in BLOCK_KEYS:
            total += bw[key].size
    return int(total)


# ─── Layer Norm ──────────────────────────────────────────────────────────────


def layer_norm_forward(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Layer normalization forward pass - normalize each position's activations to
    zero mean, unit variance (across the embedding dimension, per token).

    See https://arxiv.org/abs/1607.06450 - Ba, Kiros & Hinton (2016)

    Returns (out, mean, variance, xHat) - mean/variance/xHat are cached for backward().
    """
    mean = x.mean(axis=1)
    var = x.var(axis=1)  # population variance (divide by D), matches the original
    inv_std = 1 / np.sqrt(var + EPS)
    x_hat = (x - mean[:, None]) * inv_std[:, None]
    out = gamma[None, :] * x_hat + beta[None, :]
    return out.astype(np.float32), mean.astype(np.float32), var.astype(np.float32), x_hat.astype(np.float32)


def layer_norm_backward(
    d_out: np.ndarray,
    x_hat: np.ndarray,
    gamma: np.ndarray,
    variance: np.ndarray,
    seq_len: int,
    D: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Layer normalization backward pass - gradients for input, gamma, and beta.
    The derivative is more complex than a simple elementwise function because
    the mean and variance depend on all elements in the row.
    """
    inv_std = 1 / np.sqrt(variance + EPS)  # (S,)
    dxh = d_out * gamma[None, :]  # (S, D)
    sum_dxhat = dxh.sum(axis=1)  # (S,)
    sum_dxhat_xhat = (dxh * x_hat).sum(axis=1)  # (S,)

    d_x = inv_std[:, None] * (dxh - sum_dxhat[:, None] / D - x_hat * sum_dxhat_xhat[:, None] / D)
    d_gamma = (d_out * x_hat).sum(axis=0)
    d_beta = d_out.sum(axis=0)
    return d_x.astype(np.float32), d_gamma.astype(np.float32), d_beta.astype(np.float32)


# ─── Softmax (row-wise) ─────────────────────────────────────────────────────


def softmax_rows(x: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax - subtracts the row max before exponentiating."""
    m = np.max(x, axis=1, keepdims=True)
    e = np.exp(x - m)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


# ─── Block Forward / Backward ───────────────────────────────────────────────


@dataclass
class BlockCache:
    input: np.ndarray
    ln1Out: np.ndarray
    ln1Mean: np.ndarray
    ln1Var: np.ndarray
    ln1Hat: np.ndarray
    Q: np.ndarray
    K: np.ndarray
    V: np.ndarray
    attnWeights: np.ndarray  # (H, S, S)
    attnVals: np.ndarray
    attnOut: np.ndarray
    x1: np.ndarray
    ln2Out: np.ndarray
    ln2Mean: np.ndarray
    ln2Var: np.ndarray
    ln2Hat: np.ndarray
    ff1Out: np.ndarray
    reluOut: np.ndarray
    ff2Out: np.ndarray
    output: np.ndarray


def block_forward(x_in: np.ndarray, bw: BlockWeights, cfg: TransformerConfig) -> BlockCache:
    """
    Forward pass through one transformer block - the repeating unit of the architecture.

    Each block applies:
      1. Layer norm -> multi-head causal self-attention -> add residual
      2. Layer norm -> feed-forward network (expand -> ReLU -> project) -> add residual

    The causal mask ensures position i can only attend to positions <= i.
    """
    D, H, F = cfg.embDim, cfg.numHeads, cfg.ffDim
    S = x_in.shape[0]
    head_dim = D // H

    ln1_out, ln1_mean, ln1_var, ln1_hat = layer_norm_forward(x_in, bw["ln1Gamma"], bw["ln1Beta"])

    Q = ln1_out @ bw["wQ"] + bw["bQ"]
    K = ln1_out @ bw["wK"] + bw["bK"]
    V = ln1_out @ bw["wV"] + bw["bV"]

    attn_weights = np.zeros((H, S, S), dtype=np.float32)
    attn_vals = np.zeros((S, D), dtype=np.float32)
    scale = 1 / np.sqrt(head_dim)
    causal_mask = np.triu(np.ones((S, S), dtype=bool), k=1)  # True where j > i

    for h in range(H):
        Qh = Q[:, h * head_dim : (h + 1) * head_dim]
        Kh = K[:, h * head_dim : (h + 1) * head_dim]
        Vh = V[:, h * head_dim : (h + 1) * head_dim]

        scores = (Qh @ Kh.T) * scale
        scores = np.where(causal_mask, -np.inf, scores)
        weights = softmax_rows(scores)
        attn_weights[h] = weights

        attn_vals[:, h * head_dim : (h + 1) * head_dim] = weights @ Vh

    attn_out = attn_vals @ bw["wO"] + bw["bO"]
    x1 = x_in + attn_out

    ln2_out, ln2_mean, ln2_var, ln2_hat = layer_norm_forward(x1, bw["ln2Gamma"], bw["ln2Beta"])

    ff1_out = ln2_out @ bw["ff1W"] + bw["ff1B"]
    relu_out = np.maximum(ff1_out, 0)
    ff2_out = relu_out @ bw["ff2W"] + bw["ff2B"]

    output = x1 + ff2_out

    return BlockCache(
        input=x_in,
        ln1Out=ln1_out, ln1Mean=ln1_mean, ln1Var=ln1_var, ln1Hat=ln1_hat,
        Q=Q, K=K, V=V,
        attnWeights=attn_weights, attnVals=attn_vals, attnOut=attn_out,
        x1=x1,
        ln2Out=ln2_out, ln2Mean=ln2_mean, ln2Var=ln2_var, ln2Hat=ln2_hat,
        ff1Out=ff1_out, reluOut=relu_out, ff2Out=ff2_out,
        output=output,
    )  # fmt: skip


def block_backward(
    d_output: np.ndarray, bc: BlockCache, bw: BlockWeights, cfg: TransformerConfig, bg: BlockWeights
) -> np.ndarray:
    """
    Backward pass through one transformer block - computes gradients for all
    block parameters. Mirrors block_forward in reverse, accumulating (+=) into
    `bg`. Returns dInput so the previous block (or embeddings) can continue the chain.
    """
    D, H, F = cfg.embDim, cfg.numHeads, cfg.ffDim
    S = bc.input.shape[0]
    head_dim = D // H

    d_x1 = d_output
    d_ff2_out = d_output

    bg["ff2B"] += d_ff2_out.sum(axis=0)
    bg["ff2W"] += bc.reluOut.T @ d_ff2_out
    d_relu = d_ff2_out @ bw["ff2W"].T

    d_ff1_out = np.where(bc.ff1Out > 0, d_relu, 0).astype(np.float32)

    bg["ff1B"] += d_ff1_out.sum(axis=0)
    bg["ff1W"] += bc.ln2Out.T @ d_ff1_out
    d_ln2_out = d_ff1_out @ bw["ff1W"].T

    d_ln2_in, d_gamma2, d_beta2 = layer_norm_backward(d_ln2_out, bc.ln2Hat, bw["ln2Gamma"], bc.ln2Var, S, D)
    bg["ln2Gamma"] += d_gamma2
    bg["ln2Beta"] += d_beta2

    d_input = d_x1 + d_ln2_in
    d_attn_out = d_x1 + d_ln2_in

    bg["bO"] += d_attn_out.sum(axis=0)
    bg["wO"] += bc.attnVals.T @ d_attn_out
    d_attn_vals = d_attn_out @ bw["wO"].T

    d_q = np.zeros((S, D), dtype=np.float32)
    d_k = np.zeros((S, D), dtype=np.float32)
    d_v = np.zeros((S, D), dtype=np.float32)
    scale = 1 / np.sqrt(head_dim)

    for h in range(H):
        sl = slice(h * head_dim, (h + 1) * head_dim)
        d_attn_vals_h = d_attn_vals[:, sl]
        Vh = bc.V[:, sl]
        Qh = bc.Q[:, sl]
        Kh = bc.K[:, sl]
        weights_h = bc.attnWeights[h]  # (S, S), zero where j > i

        d_v[:, sl] += weights_h.T @ d_attn_vals_h

        d_weights = d_attn_vals_h @ Vh.T  # (S, S); garbage at j>i, masked out below
        dot_sum = (d_weights * weights_h).sum(axis=1)  # (S,) - safe since weights_h=0 at j>i
        d_scores = weights_h * (d_weights - dot_sum[:, None]) * scale  # zero at j>i (weights_h factor)

        d_q[:, sl] += d_scores @ Kh
        d_k[:, sl] += d_scores.T @ Qh

    bg["bQ"] += d_q.sum(axis=0)
    bg["wQ"] += bc.ln1Out.T @ d_q
    bg["bK"] += d_k.sum(axis=0)
    bg["wK"] += bc.ln1Out.T @ d_k
    bg["bV"] += d_v.sum(axis=0)
    bg["wV"] += bc.ln1Out.T @ d_v

    d_ln1_out = d_q @ bw["wQ"].T + d_k @ bw["wK"].T + d_v @ bw["wV"].T

    d_ln1_in, d_gamma1, d_beta1 = layer_norm_backward(d_ln1_out, bc.ln1Hat, bw["ln1Gamma"], bc.ln1Var, S, D)
    bg["ln1Gamma"] += d_gamma1
    bg["ln1Beta"] += d_beta1

    d_input = d_input + d_ln1_in
    return d_input.astype(np.float32)


# ─── Forward Pass ────────────────────────────────────────────────────────────


@dataclass
class ForwardCache:
    tokenIds: list[int]
    x0: np.ndarray
    blockCaches: list[BlockCache]
    lnFOut: np.ndarray
    lnFMean: np.ndarray
    lnFVar: np.ndarray
    lnFHat: np.ndarray
    logits: np.ndarray
    probs: np.ndarray


def forward(token_ids: list[int], w: TransformerWeights, cfg: TransformerConfig) -> ForwardCache:
    """
    Full forward pass - token IDs in, probability distribution over vocabulary out.

    Pipeline: look up token + positional embeddings -> N transformer blocks
    -> final layer norm -> linear projection to vocab size -> softmax -> probabilities.
    """
    D = cfg.embDim
    S = len(token_ids)

    ids = np.asarray(token_ids, dtype=np.int64)
    x0 = (w.tokEmb[ids] + w.posEmb[:S]).astype(np.float32)

    block_caches: list[BlockCache] = []
    x = x0
    for bw in w.blocks:
        bc = block_forward(x, bw, cfg)
        block_caches.append(bc)
        x = bc.output

    ln_f_out, ln_f_mean, ln_f_var, ln_f_hat = layer_norm_forward(x, w.lnFGamma, w.lnFBeta)

    logits = ln_f_out @ w.headW + w.headB
    probs = softmax_rows(logits)

    return ForwardCache(
        tokenIds=token_ids,
        x0=x0,
        blockCaches=block_caches,
        lnFOut=ln_f_out,
        lnFMean=ln_f_mean,
        lnFVar=ln_f_var,
        lnFHat=ln_f_hat,
        logits=logits,
        probs=probs,
    )


# ─── Loss ────────────────────────────────────────────────────────────────────


def cross_entropy_loss(probs: np.ndarray, targets: list[int], seq_len: int, V: int) -> float:
    """
    Cross-entropy loss - how far the model's predictions are from the true next
    tokens. Perfect prediction -> loss 0; terrible prediction -> huge loss.
    """
    idx = np.arange(seq_len)
    p = probs[idx, np.asarray(targets, dtype=np.int64)]
    loss = -np.log(p + 1e-10).sum()
    return float(loss / seq_len)


# ─── Backward Pass ───────────────────────────────────────────────────────────


def backward(
    cache: ForwardCache,
    targets: list[int],
    w: TransformerWeights,
    cfg: TransformerConfig,
    grads: TransformerWeights,
) -> None:
    """
    Full backward pass - compute gradients for every parameter in the model.
    Gradients are accumulated (+=) into `grads`, not overwritten, so multiple
    sequences can contribute before a single optimizer step.
    """
    V, D = cfg.vocabSize, cfg.embDim
    S = len(cache.tokenIds)

    d_logits = cache.probs.copy() / S
    d_logits[np.arange(S), np.asarray(targets, dtype=np.int64)] -= 1 / S

    grads.headB += d_logits.sum(axis=0)
    grads.headW += cache.lnFOut.T @ d_logits
    d_x = d_logits @ w.headW.T

    last_block_output = cache.blockCaches[-1].output if cache.blockCaches else cache.x0
    d_x, d_gamma_f, d_beta_f = layer_norm_backward(d_x, cache.lnFHat, w.lnFGamma, cache.lnFVar, S, D)
    grads.lnFGamma += d_gamma_f
    grads.lnFBeta += d_beta_f

    for i in range(len(cache.blockCaches) - 1, -1, -1):
        d_x = block_backward(d_x, cache.blockCaches[i], w.blocks[i], cfg, grads.blocks[i])

    ids = np.asarray(cache.tokenIds, dtype=np.int64)
    np.add.at(grads.tokEmb, ids, d_x)  # scatter-add - handles repeated token ids within a sequence
    grads.posEmb[:S] += d_x


# ─── Adam Optimizer ──────────────────────────────────────────────────────────


def _adam_update_param(param: np.ndarray, grad: np.ndarray, buf: AdamPair, lr: float, bc1: float, bc2: float,
                        beta1: float, beta2: float, eps: float) -> None:  # fmt: skip
    buf.m[...] = beta1 * buf.m + (1 - beta1) * grad
    buf.v[...] = beta2 * buf.v + (1 - beta2) * grad * grad
    m_hat = buf.m / bc1
    v_hat = buf.v / bc2
    param -= lr * m_hat / (np.sqrt(v_hat) + eps)


def adam_update(
    w: TransformerWeights,
    grads: TransformerWeights,
    buf: AdamBuf,
    lr: float,
    t: int,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> None:
    """
    Adam optimizer step - update all model weights using adaptive learning rates.
    See https://arxiv.org/abs/1412.6980 - Kingma & Ba (2014)
    """
    bc1 = 1 - beta1**t
    bc2 = 1 - beta2**t
    args = (lr, bc1, bc2, beta1, beta2, eps)

    _adam_update_param(w.tokEmb, grads.tokEmb, buf.tokEmb, *args)
    _adam_update_param(w.posEmb, grads.posEmb, buf.posEmb, *args)

    for i in range(len(w.blocks)):
        for key in BLOCK_KEYS:
            _adam_update_param(w.blocks[i][key], grads.blocks[i][key], buf.blocks[i][key], *args)

    _adam_update_param(w.lnFGamma, grads.lnFGamma, buf.lnFGamma, *args)
    _adam_update_param(w.lnFBeta, grads.lnFBeta, buf.lnFBeta, *args)
    _adam_update_param(w.headW, grads.headW, buf.headW, *args)
    _adam_update_param(w.headB, grads.headB, buf.headB, *args)


# ─── Text Generation ─────────────────────────────────────────────────────────


def generate_text(
    w: TransformerWeights,
    cfg: TransformerConfig,
    seed_ids: list[int],
    max_len: int,
    idx_to_token: list[str],
    temperature: float = 0.8,
    top_p: float = 0.9,
    seq_len: int | None = None,
) -> str:
    """
    Autoregressive text generation - feed tokens in, sample the next one, repeat.

    At each step: forward pass on the current window -> temperature scaling ->
    nucleus (top-p) sampling: sort tokens by probability, keep the smallest set
    whose cumulative probability exceeds top_p, sample from that set.

    See https://arxiv.org/abs/1904.09751 - Holtzman et al. (2019)
    """
    window_size = seq_len if seq_len is not None else cfg.contextLen
    ids = list(seed_ids)

    for _ in range(max_len):
        context_ids = ids[-window_size:]
        cache = forward(context_ids, w, cfg)
        last_pos = len(context_ids) - 1

        logits = cache.logits[last_pos].astype(np.float64) / temperature

        m = np.max(logits)
        probs = np.exp(logits - m)
        probs /= probs.sum()

        order = np.argsort(-probs)  # descending by probability

        cum_prob = 0.0
        nucleus_idx: list[int] = []
        nucleus_prob: list[float] = []
        for idx in order:
            nucleus_idx.append(int(idx))
            p = float(probs[idx])
            nucleus_prob.append(p)
            cum_prob += p
            if cum_prob >= top_p:
                break

        nucleus_sum = sum(nucleus_prob)
        r = rand() * nucleus_sum
        cumulative = 0.0
        sampled = nucleus_idx[0]
        for idx, p in zip(nucleus_idx, nucleus_prob):
            cumulative += p
            if r < cumulative:
                sampled = idx
                break

        ids.append(sampled)

    return "".join(idx_to_token[i] for i in ids)
