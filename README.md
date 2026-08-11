# How LLMs Work (Python port)

A Python/FastAPI port of the original TypeScript **[llm-internals](../llm-internals)** app —
an interactive site that walks through every stage of the LLM pipeline, from pattern matching
to training a decoder-only transformer from scratch, with working code you can run locally.

Every algorithm is implemented by hand (BPE, backprop, Word2Vec, transformer attention/backprop) —
NumPy is used only for array storage and BLAS-backed matrix multiplication, not for any
higher-level ML functionality (no PyTorch/TensorFlow/scikit-learn).

- [How LLMs Work (Python port)](#how-llms-work-python-port)
  - [Stack](#stack)
  - [Setup](#setup)
  - [Sections](#sections)
    - [1. Simple Chat — Pattern Matching](#1-simple-chat--pattern-matching)
    - [2. XOR Neural Net — Backpropagation](#2-xor-neural-net--backpropagation)
    - [3. BPE Tokenizer — From Scratch](#3-bpe-tokenizer--from-scratch)
    - [4. Train Embeddings — Word2Vec Skip-Gram](#4-train-embeddings--word2vec-skip-gram)
    - [5. Train Transformer — GPT From Scratch](#5-train-transformer--gpt-from-scratch)
  - [Architecture](#architecture)
  - [Differences from the TypeScript version](#differences-from-the-typescript-version)
  - [References](#references)

## Stack

- [FastAPI](https://fastapi.tiangolo.com) — server, routing, request validation (pydantic)
- [NumPy](https://numpy.org) — array storage + matrix multiplication only
- Vanilla JS/HTML/CSS frontend (no build step) — a direct functional port of the original
  React UI, using the Fetch API + `ReadableStream` to consume Server-Sent Events
- [uv](https://docs.astral.sh/uv/) — Python packaging and virtual environments

## Setup

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) (which manages the
Python version and virtual env for you — no separate Python install needed).

```sh
uv sync
uv run uvicorn app.main:app --reload
```

Then open <http://localhost:8000>.

## Sections

### 1. Simple Chat — Pattern Matching

The simplest possible "AI": an ELIZA-style chatbot that responds with if-statements, streamed
word by word via SSE. Same plumbing as ChatGPT, zero intelligence.

- Route: [`app/routes/simple_chat.py`](app/routes/simple_chat.py)

### 2. XOR Neural Net — Backpropagation

Trains a neural network live. A single-layer perceptron fails on XOR (proving Minsky/Papert
right, 1969). A multi-layer network succeeds via backpropagation (Rumelhart/Hinton/Williams,
1986) — the same algorithm every neural network uses today.

- Route: [`app/routes/neural_net.py`](app/routes/neural_net.py)

### 3. BPE Tokenizer — From Scratch

A from-scratch Byte Pair Encoding implementation that trains on your input text. Watch merge
steps stream in as the algorithm builds a vocabulary from characters to subwords — the same
algorithm GPT-2, GPT-4, and LLaMA use.

- Route: [`app/routes/bpe_tokenize.py`](app/routes/bpe_tokenize.py)
- Library: [`app/lib/bpe.py`](app/lib/bpe.py)

### 4. Train Embeddings — Word2Vec Skip-Gram

Trains word embeddings from scratch using Skip-gram with negative sampling (Mikolov et al.,
2013). Watch loss drop and vector geometry emerge: similar words cluster, and vector arithmetic
works — `king - man + woman ≈ queen`.

- Route: [`app/routes/train_embed/index.py`](app/routes/train_embed/index.py)
- Training loop: [`app/routes/train_embed/train.py`](app/routes/train_embed/train.py)
- Corpus: [`app/routes/train_embed/corpus.py`](app/routes/train_embed/corpus.py)

### 5. Train Transformer — GPT From Scratch

A decoder-only transformer (Vaswani et al., 2017 / Radford et al., 2018 — GPT-1 style), with
every operation hand-derived: token/positional embeddings, multi-head causal self-attention,
layer normalization, feed-forward layers, backpropagation through all of it, and Adam. Trained
on a small story corpus with **data-parallel multiprocessing**.

- Route: [`app/routes/train_transformer/index.py`](app/routes/train_transformer/index.py)
- Model (forward/backward/Adam/generation): [`app/routes/train_transformer/transformer.py`](app/routes/train_transformer/transformer.py)
- Training orchestrator: [`app/routes/train_transformer/train.py`](app/routes/train_transformer/train.py)
- Shared-memory weight/gradient layout: [`app/routes/train_transformer/weight_layout.py`](app/routes/train_transformer/weight_layout.py)
- Worker process: [`app/routes/train_transformer/worker.py`](app/routes/train_transformer/worker.py)

## Architecture

```
app/
  main.py                    FastAPI app, routers, static file serving
  sse.py                     Server-Sent Events emitter
  schemas.py                 pydantic request models
  lib/
    bpe.py                   Byte Pair Encoding (shared by tokenizer + embeddings + transformer)
    mathutils.py             cosine similarity
  routes/
    simple_chat.py
    bpe_tokenize.py
    neural_net.py
    train_embed/
      corpus.py               training corpus + BPE-based tokenizer + vocab builder
      train.py                 Skip-gram training loop
      index.py                 route
    train_transformer/
      matrix.py                 seeded PRNG (mulberry32) + Xavier init
      transformer.py             forward/backward/Adam/generation (NumPy)
      weight_layout.py           shared-memory buffer layout for multiprocessing
      worker.py                  worker-process entry point
      train.py                   training orchestrator (spawns workers, runs epochs)
      index.py                   route
  static/
    index.html, app.js, styles.css, sse.js    vanilla JS frontend (no build step)
```

Every route streams results over Server-Sent Events, using the same event flow as the
original: an `init`/stats event, a series of progress events (epochs, merge steps, tokens),
and a final `done` event with the full result. `.data/` (created on first run) caches trained
weights so repeated requests with identical training parameters return instantly.

## Differences from the TypeScript version

- **Parallelism**: the original used Node `worker_threads` + `SharedArrayBuffer`. Python has a
  GIL, so this port uses `multiprocessing.Process` + `multiprocessing.shared_memory` instead —
  worker *processes* (not threads) read shared weights and accumulate gradients into their own
  shared-memory buffer, which the main process sums and applies via one Adam step per epoch.
  This is the direct structural analogue, not an approximation.
- **Matrix math**: the TS implementation stores tensors as flat `Float32Array`s with manual
  index arithmetic. This port uses 2D NumPy arrays for the same math — functionally identical,
  but more readable and BLAS-accelerated. The gradient formulas and per-block/per-head
  structure are preserved exactly (verified against the original with a numerical gradient
  check across every parameter tensor).
- **Seeded randomness**: the `mulberry32` PRNG used for weight initialization and sampling was
  ported bit-for-bit and verified against the original JavaScript to produce an identical
  output sequence for the same seed.
- **Frontend**: the original React app is replaced with a small vanilla JS/HTML/CSS frontend
  (no build step) that talks to the same SSE endpoints the same way.

## References

- Weizenbaum, J. (1966). *ELIZA*. <https://dl.acm.org/doi/10.1145/365153.365168>
- Minsky, M. & Papert, S. (1969). *Perceptrons*.
- Rumelhart, D., Hinton, G. & Williams, R. (1986). *Learning representations by
  back-propagating errors*. <https://www.nature.com/articles/323533a0>
- Sennrich, R., Haddow, B. & Birch, A. (2016). *Neural Machine Translation of Rare Words with
  Subword Units* (BPE). <https://arxiv.org/abs/1508.07909>
- Mikolov, T. et al. (2013). *Efficient Estimation of Word Representations in Vector Space*
  (Word2Vec). <https://arxiv.org/abs/1301.3781>
- Mikolov, T. et al. (2013). *Distributed Representations of Words and Phrases and their
  Compositionality* (negative sampling). <https://arxiv.org/abs/1310.4546>
- Vaswani, A. et al. (2017). *Attention Is All You Need*. <https://arxiv.org/abs/1706.03762>
- Ba, J., Kiros, R. & Hinton, G. (2016). *Layer Normalization*. <https://arxiv.org/abs/1607.06450>
- Glorot, X. & Bengio, Y. (2010). *Understanding the difficulty of training deep feedforward
  neural networks* (Xavier init). <https://proceedings.mlr.press/v9/glorot10a.html>
- Kingma, D. & Ba, J. (2014). *Adam: A Method for Stochastic Optimization*.
  <https://arxiv.org/abs/1412.6980>
- Radford, A. et al. (2018). *Improving Language Understanding by Generative Pre-Training*
  (GPT-1). <https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf>
- Holtzman, A. et al. (2019). *The Curious Case of Neural Text Degeneration* (nucleus/top-p
  sampling). <https://arxiv.org/abs/1904.09751>
