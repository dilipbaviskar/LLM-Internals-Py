"""
Train embeddings route - trains a Word2Vec Skip-gram model from scratch and streams results.

SSE event flow:
1. "init" - corpus and model stats (vocab size, dimensions, training pairs)
2. "epoch" x ~50 - loss values during training
3. "done" - embeddings, neighbors, similarities, analogies for the query words

Direct port of src/routes/train-embed/index.ts.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.routes.train_embed.train import train_skip_gram
from app.schemas import TrainEmbedRequest
from app.sse import sse_response_generator

router = APIRouter()


def _is_result(value: dict[str, Any]) -> bool:
    return "embeddings" in value


def _is_init(value: dict[str, Any]) -> bool:
    return "vocabSize" in value


@router.post("/train-embed")
async def train_embed(body: TrainEmbedRequest) -> StreamingResponse:
    opts = {
        "words": body.words,
        "epochs": body.epochs,
        "dimensions": body.dimensions,
        "windowSize": body.windowSize,
        "negativeSamples": body.negativeSamples,
    }
    trainer = train_skip_gram(opts)

    async def produce(emit) -> None:
        async for result in trainer:
            if _is_result(result):
                await emit(result, "done")
            elif _is_init(result):
                await emit(result, "init")
            else:
                await emit(result, "epoch", 0.02)

    return StreamingResponse(sse_response_generator(produce), media_type="text/event-stream")
