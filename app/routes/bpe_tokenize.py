"""
BPE tokenizer route - trains Byte Pair Encoding on user input and streams every merge step.

SSE event flow:
1. "init" - corpus stats (character count, word count)
2. "merge" x N - one event per BPE merge (pair, frequency, new token, vocab size)
3. "result" - final tokenization of the input with compression ratio

Direct port of src/routes/bpe-tokenize.ts.
"""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.lib.bpe import apply_merges, count_words, train_bpe
from app.schemas import ChatRequest
from app.sse import sse_response_generator

router = APIRouter()


@router.post("/bpe-tokenize")
async def bpe_tokenize(body: ChatRequest) -> StreamingResponse:
    message = body.message
    word_freqs = count_words(message)
    characters = list(message)

    merges, _ = train_bpe(word_freqs)

    async def produce(emit) -> None:
        await emit(
            {
                "corpus": message,
                "characters": characters[:200] if len(characters) > 200 else characters,
                "charCount": len(characters),
                "wordCount": len(word_freqs),
            },
            "init",
            0.8,
        )

        vocab = set(characters)
        total_token_count = len(characters)

        for i, m in enumerate(merges):
            vocab.add(m.merged)
            total_token_count -= m.frequency

            await emit(
                {
                    "step": i + 1,
                    "pair": list(m.pair),
                    "frequency": m.frequency,
                    "newToken": m.merged,
                    "vocabSize": len(vocab),
                    "tokenCount": total_token_count,
                },
                "merge",
            )

        input_tokens = apply_merges(message, merges)

        await emit(
            {
                "inputTokens": input_tokens,
                "tokenCount": len(input_tokens),
                "originalCharCount": len(message),
                "compressionRatio": (
                    f"{(len(message) / len(input_tokens)):.1f}x" if len(message) > 0 else "N/A"
                ),
            },
            "result",
        )

    return StreamingResponse(sse_response_generator(produce), media_type="text/event-stream")
