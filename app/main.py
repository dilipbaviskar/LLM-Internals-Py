"""
LLM Internals (Python port) - FastAPI application entrypoint.

Serves the static single-page frontend and mounts every demo route:
  POST /api/simple-chat        - pattern-matching chatbot (ELIZA-style)
  POST /api/bpe-tokenize       - Byte Pair Encoding tokenizer, streamed merge-by-merge
  POST /api/neural-net         - XOR perceptron vs. multi-layer network (backprop)
  POST /api/train-embed        - Word2Vec Skip-gram embeddings from scratch
  POST /api/train-transformer  - decoder-only transformer, trained with multiprocessing

Run with:
    uv run uvicorn app.main:app --reload

Direct port of src/index.tsx.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.routes import bpe_tokenize, neural_net, simple_chat
from app.routes.train_embed import index as train_embed_route
from app.routes.train_transformer import index as train_transformer_route

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="LLM Internals", description="From-scratch LLM building blocks, demonstrated live.")

app.include_router(simple_chat.router, prefix="/api")
app.include_router(bpe_tokenize.router, prefix="/api")
app.include_router(neural_net.router, prefix="/api")
app.include_router(train_embed_route.router, prefix="/api")
app.include_router(train_transformer_route.router, prefix="/api")

app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/{page}")
async def spa_fallback(page: str) -> FileResponse:
    """Single-page app: any non-API, non-asset path serves the same index.html
    (the frontend's own tab router handles which demo to show)."""
    return FileResponse(STATIC_DIR / "index.html")
