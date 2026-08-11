import re
from collections import Counter

MAX_MERGES = 1000
PRE_TOKEN_RE = re.compile(r"\w+|\s|[^\w\s]", re.UNICODE)


def count_words(text: str, regex: re.Pattern = PRE_TOKEN_RE):
    matches = regex.findall(text)
    counts = Counter(matches)
    return counts


def merge_tokens(tokens, pair, merged):
    result = []
    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
            result.append(merged)
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return result


def train_bpe(word_freqs, max_merges=MAX_MERGES):
    word_splits = {word: list(word) for word in word_freqs.keys()}
    merges = []

    for _ in range(max_merges):
        pair_freq = {}
        for word, tokens in word_splits.items():
            weight = word_freqs[word]
            for i in range(len(tokens) - 1):
                key = f"{tokens[i]}\0{tokens[i + 1]}"
                pair_freq[key] = pair_freq.get(key, 0) + weight

        if not pair_freq:
            break

        best_key, best_count = "", 0
        for key, count in pair_freq.items():
            if count > best_count:
                best_count = count
                best_key = key

        a, b = best_key.split("\0")
        merged = a + b

        for word, tokens in list(word_splits.items()):
            word_splits[word] = merge_tokens(tokens, (a, b), merged)

        merges.append({"pair": [a, b], "merged": merged, "frequency": best_count})

    return {"merges": merges, "word_splits": word_splits}


def apply_merges(text: str, merges, regex: re.Pattern = PRE_TOKEN_RE):
    pre_tokens = regex.findall(text)
    result = []
    for pre_token in pre_tokens:
        tokens = list(pre_token)
        for merge in merges:
            tokens = merge_tokens(tokens, merge["pair"], merge["merged"])
        result.extend(tokens)
    return result


def handle_bpe_tokenize(body):
    message = body.get("message", "")
    word_freqs = count_words(message)
    characters = list(message)

    result = train_bpe(word_freqs)
    merges = result["merges"]

    events = [{
        "event": "init",
        "data": {
            "corpus": message,
            "characters": characters[:200] if len(characters) > 200 else characters,
            "charCount": len(characters),
            "wordCount": len(word_freqs),
        },
        "delay": 800,
    }]

    vocab = set(characters)
    total_token_count = len(characters)

    for i, merge in enumerate(merges):
        vocab.add(merge["merged"])
        total_token_count -= merge["frequency"]
        events.append({
            "event": "merge",
            "data": {
                "step": i + 1,
                "pair": merge["pair"],
                "frequency": merge["frequency"],
                "newToken": merge["merged"],
                "vocabSize": len(vocab),
                "tokenCount": total_token_count,
            },
            "delay": 0,
        })

    input_tokens = apply_merges(message, merges)
    events.append({
        "event": "result",
        "data": {
            "inputTokens": input_tokens,
            "tokenCount": len(input_tokens),
            "originalCharCount": len(message),
            "compressionRatio": f"{len(message) / len(input_tokens):.1f}x" if message and len(input_tokens) else "N/A",
        },
        "delay": 0,
    })

    return events
