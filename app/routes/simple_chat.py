"""
Simple pattern-matching chatbot - the "simplest possible thing inside the black box."

Demonstrates that the streaming plumbing (SSE) works identically whether the
"intelligence" is a trillion-parameter AI model or twenty lines of if-statements.
The words stream in word by word, creating the same "typing effect" as ChatGPT.

Based on ELIZA, created in 1966 by MIT professor Joseph Weizenbaum.
See https://dl.acm.org/doi/10.1145/365153.365168

SSE event flow:
1. "start" - signals the UI to show a loading state
2. "word" x N - one event per word, streamed with 200ms delays
3. "done" - signals completion

Direct port of src/routes/simple-chat.ts.
"""

from __future__ import annotations

import random
import re

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.schemas import ChatRequest
from app.sse import sse_response_generator

router = APIRouter()

GREETINGS = ["hello", "hi", "hey", "morning", "afternoon", "evening"]

_PUNCT_RE = re.compile(r"[!?.;,:\"']")


def _get_random_continuation() -> str:
    """Returns a random fallback response when no pattern matches - ELIZA's "tell me more."."""
    continuations = [
        "Please go on.",
        "Can you tell me more about that?",
        "Tell me more.",
        "How does that make you feel?",
    ]
    return random.choice(continuations)


def get_simple_chat_response(message: str) -> str:
    """
    Pattern-matches the user's message and returns a canned response. This is
    the entire "AI" - a chain of string checks:
    - Greetings ("hello", "hi", "hey")
    - "I feel X" -> "Why do you feel X?" (ELIZA's signature move)
    - "my X" -> "Tell me more about your X"
    - "worried" -> a follow-up question
    - Everything else -> random continuation
    """
    message_lower = message.lower()
    words = [
        _PUNCT_RE.sub("", w)
        for w in message_lower.split(" ")
    ]
    words = [w for w in words if w.strip() != ""]

    if any(greet in words for greet in GREETINGS):
        return "Hello! How can I help you today?"

    i_feel = "i feel"
    if message_lower.startswith(i_feel):
        feeling = message_lower[len(i_feel) + 1 :].replace(" i ", " you ")
        return f"Why do you feel {feeling}?"

    subject_index = (words.index("my") + 1) if "my" in words else 0
    if subject_index > 0 and subject_index < len(words):
        subject = words[subject_index]
        return f"Tell me more about your {subject}."

    if "worried" in message_lower:
        return "How long have you been worried about this?"

    return _get_random_continuation()


@router.post("/simple-chat")
async def simple_chat(body: ChatRequest) -> StreamingResponse:
    response = get_simple_chat_response(body.message)
    words = response.split(" ")

    async def produce(emit) -> None:
        await emit({}, "start", 1.0)
        for word in words:
            await emit({"word": word}, "word", 0.2)
        await emit({}, "done")

    return StreamingResponse(sse_response_generator(produce), media_type="text/event-stream")
