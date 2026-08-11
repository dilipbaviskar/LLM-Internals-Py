"""
Shared BPE (Byte Pair Encoding) tokenizer - used by the BPE demo, Skip-gram
embeddings, and transformer training.

BPE starts with individual characters and iteratively merges the most frequent
adjacent pair into a new token. After enough merges, characters become subwords,
then whole words. GPT-2, GPT-4, and LLaMA all use this algorithm.

See https://arxiv.org/abs/1508.07909 - Sennrich, Haddow & Birch (2016)
"Neural Machine Translation of Rare Words with Subword Units"

Direct port of src/server/lib/bpe.ts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_MERGES = 1000

# Splits text into words, spaces, and punctuation - just like real tokenizers
# do before BPE runs. Mirrors the TS regex /\w+|\s|[^\w\s]/g.
#
# "the cat sat!".split with this pattern -> ["the", " ", "cat", " ", "sat", "!"]
# BPE learns merges inside "the", "cat", "sat" independently. It can never merge
# "cat" + " " because they're in separate chunks.
PRE_TOKEN_RE = re.compile(r"\w+|\s|[^\w\s]")


@dataclass
class Merge:
    pair: tuple[str, str]
    merged: str
    frequency: int


def count_words(text: str, regex: re.Pattern[str] = PRE_TOKEN_RE) -> dict[str, int]:
    """
    Splits raw text into pre-tokens (words, spaces, punctuation) and counts how
    often each one appears.

    This is the key optimization that makes BPE scale to trillions of tokens.
    Instead of running BPE on the full text, we count unique word types and their
    frequencies, then weight pair counts by those frequencies.
    """
    counts: dict[str, int] = {}
    for word in regex.findall(text):
        counts[word] = counts.get(word, 0) + 1
    return counts


def merge_tokens(tokens: list[str], pair: tuple[str, str], merged: str) -> list[str]:
    """
    Replaces every occurrence of an adjacent pair with a single merged token.

    Example: merge_tokens(["c", "a", "t", "s"], ("c", "a"), "ca") -> ["ca", "t", "s"]
    """
    result: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        if i < n - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
            result.append(merged)
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return result


def train_bpe(word_freqs: dict[str, int], max_merges: int = MAX_MERGES) -> tuple[list[Merge], dict[str, list[str]]]:
    """
    Trains a BPE tokenizer using word frequencies - the same approach as real
    tokenizers (GPT-2, GPT-4, LLaMA). Each merge is applied within every word
    independently, so tokens never cross word boundaries.

    Stops when max_merges is reached or when no pairs remain.
    """
    word_splits: dict[str, list[str]] = {word: list(word) for word in word_freqs}
    merges: list[Merge] = []

    for _ in range(max_merges):
        pair_freq: dict[tuple[str, str], int] = {}
        for word, tokens in word_splits.items():
            weight = word_freqs[word]
            for i in range(len(tokens) - 1):
                key = (tokens[i], tokens[i + 1])
                pair_freq[key] = pair_freq.get(key, 0) + weight

        if not pair_freq:
            break

        best_key = max(pair_freq, key=lambda k: pair_freq[k])
        best_count = pair_freq[best_key]

        a, b = best_key
        merged = a + b

        for word, tokens in word_splits.items():
            word_splits[word] = merge_tokens(tokens, (a, b), merged)

        merges.append(Merge(pair=(a, b), merged=merged, frequency=best_count))

    return merges, word_splits


def apply_merges(text: str, merges: list[Merge], regex: re.Pattern[str] = PRE_TOKEN_RE) -> list[str]:
    """
    Tokenizes new text by pre-tokenizing then replaying the learned merge rules,
    in order, within each pre-token. Mirrors how a trained tokenizer is used at
    inference time.
    """
    pre_tokens = regex.findall(text)
    result: list[str] = []
    for pre_token in pre_tokens:
        tokens = list(pre_token)
        for m in merges:
            tokens = merge_tokens(tokens, m.pair, m.merged)
        result.extend(tokens)
    return result


def train_bpe_on_text(
    text: str, max_merges: int = MAX_MERGES, regex: re.Pattern[str] = PRE_TOKEN_RE
) -> tuple[list[Merge], dict[str, list[str]]]:
    """Convenience: train BPE directly on a text string."""
    return train_bpe(count_words(text, regex), max_merges)
