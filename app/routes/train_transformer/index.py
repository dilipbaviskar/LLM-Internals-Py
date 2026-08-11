"""
Train transformer route - trains a decoder-only transformer from scratch on a
story corpus and streams progress, periodic samples, and a final result.

SSE event flow:
1. "init" - model config, param count, corpus stats
2. "epoch" - loss (and, periodically, a generated sample) every ~10 epochs
3. "done" - final loss and all collected samples

Direct port of src/routes/train-transformer/index.ts.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.routes.train_transformer.train import train_transformer
from app.schemas import TrainTransformerRequest
from app.sse import sse_response_generator

router = APIRouter()


def _is_result(value: dict[str, Any]) -> bool:
    return "architecture" in value


def _is_init(value: dict[str, Any]) -> bool:
    return "vocabSize" in value


@router.post("/train-transformer")
async def train_transformer_route(body: TrainTransformerRequest) -> StreamingResponse:
    opts = {
        "epochs": body.epochs,
        "temperature": body.temperature,
        "topP": body.topP,
        "numLayers": body.numLayers,
        "maxTokens": body.maxTokens,
    }
    trainer = train_transformer(opts)

    async def produce(emit) -> None:
        async for result in trainer:
            if _is_result(result):
                await emit(result, "done")
            elif _is_init(result):
                await emit(result, "init")
            else:
                await emit(result, "epoch")

    return StreamingResponse(sse_response_generator(produce), media_type="text/event-stream")
