"""Pydantic request schemas - direct port of src/schemas/*.ts (zod -> pydantic)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Used by simple chat and BPE tokenizer routes."""

    message: str = Field(min_length=1)

    @field_validator("message")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Message must not be empty")
        return v


class NeuralNetRequest(BaseModel):
    mode: Literal["single-layer", "multi-layer"]
    epochs: int = Field(default=5000, ge=100, le=100_000)


class TrainEmbedRequest(BaseModel):
    words: list[str] = Field(min_length=1, max_length=10)
    epochs: int = Field(default=10_000, ge=10, le=10_000)
    dimensions: int = Field(default=32, ge=4, le=64)
    windowSize: int = Field(default=2, ge=1, le=5)
    negativeSamples: int = Field(default=5, ge=1, le=10)

    @field_validator("words")
    @classmethod
    def words_non_empty(cls, v: list[str]) -> list[str]:
        for w in v:
            if len(w) < 1:
                raise ValueError("Each word must be non-empty")
        return v


class TrainTransformerRequest(BaseModel):
    epochs: int = Field(default=300, ge=50, le=2000)
    temperature: float = Field(default=0.8, ge=0.1, le=2.0)
    topP: float = Field(default=0.9, ge=0.1, le=1.0)
    numLayers: int = Field(default=2, ge=1, le=6)
    maxTokens: int = Field(default=40, ge=3, le=500)
