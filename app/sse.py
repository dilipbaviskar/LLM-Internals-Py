"""
Server-Sent Events (SSE) emitter for streaming JSON data to the browser.

SSE is the protocol that makes ChatGPT's "typing effect" work. Instead of
waiting for the entire response, the server pushes data piece by piece over
a long-lived HTTP connection. Each piece arrives the moment it's ready.

Every route in this app uses SSE to stream results - tokens appearing one
at a time, training epochs ticking by, merge steps animating in. The flow is:

1. Route handler creates an async generator that yields SSE-formatted strings
2. Call `emit(data, event, delay)` to format+sleep between each piece
3. Return a `StreamingResponse(generator, media_type="text/event-stream")`
4. The client's `readSSE()` (app/static/sse.js) parses each event and updates the UI

Mirrors src/server/lib/sse.ts from the original TypeScript implementation.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator


def format_sse(data: Any, event: str) -> str:
    """Serializes `data` as JSON and formats it as a single SSE frame."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


class Emitter:
    """
    Wraps an asyncio.Queue-like pattern for emitting SSE events from within
    a route handler, used together with `sse_stream`.

    Usage:
        async def gen():
            async with sse_stream() as (stream, emit):
                await emit({"count": 7}, "start", delay=1.0)
                await emit({"token": "hello"}, "token", delay=0.05)
                await emit({"done": True}, "done")
    """

    def __init__(self) -> None:
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def emit(self, data: Any, event: str, delay: float | None = None) -> None:
        """Queues a JSON event. Optionally sleeps `delay` seconds afterward -
        used to pace streaming animations so users can watch tokens/steps
        appear one at a time."""
        await self._queue.put(format_sse(data, event))
        if delay:
            await asyncio.sleep(delay)

    async def emit_error(self, err: Exception | str) -> None:
        """Emits an error event. The client's reader surfaces this as `result.error`."""
        message = str(err)
        await self._queue.put(format_sse({"error": message}, "error"))

    async def _close(self) -> None:
        await self._queue.put(None)

    async def stream(self) -> AsyncIterator[str]:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            yield item


def sse_response_generator(producer):
    """
    Wraps an async generator function `producer(emit) -> None` into a raw
    SSE byte stream generator suitable for `StreamingResponse`.

    `producer` should be an async function that takes an `emit` callable
    (`async def emit(data, event, delay=None)`) and calls it as many times
    as needed. Any exception raised is surfaced as an "error" SSE event.
    """

    async def generator() -> AsyncIterator[str]:
        emitter = Emitter()

        async def run() -> None:
            try:
                await producer(emitter.emit)
            except Exception as exc:  # noqa: BLE001 - surfaced to client as SSE error
                await emitter.emit_error(exc)
            finally:
                await emitter._close()

        task = asyncio.create_task(run())
        try:
            async for chunk in emitter.stream():
                yield chunk
        finally:
            if not task.done():
                task.cancel()

    return generator()
