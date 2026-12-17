# src/orqestra/llm/streaming.py
"""Streaming wrappers, and the bridge that lets synchronous code use the async client.

``ChatStream`` is what ``llm.astream(...)`` returns: an async iterator of stream events that
remembers the final ``ChatResponse``. ``SyncChatStream`` is the same thing for ``for`` loops.

Notebooks already have a running event loop, so ``asyncio.run`` fails there. Every synchronous
call (``llm.chat``, ``for event in llm.stream(...)``) is therefore sent to one background event
loop (``run_sync``). That works the same in scripts, notebooks and web handlers, and keeps
ambient context (the active ``RunContext``) intact.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Coroutine, Iterator
from typing import Any, TypeVar

from orqestra.core.events import (
    StreamEnd,
    StreamEvent,
    StreamStart,
    TextDelta,
    ToolCallDelta,
    ToolCallStart,
    UsageEvent,
)
from orqestra.core.types import ChatResponse

__all__ = ["ChatStream", "SyncChatStream"]

T = TypeVar("T")


_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_thread: threading.Thread | None = None


def _ensure_loop() -> asyncio.AbstractEventLoop:
    global _loop, _thread

    with _lock:
        if _loop is None or _loop.is_closed() or _thread is None or not _thread.is_alive():
            loop = asyncio.new_event_loop()
            thread = threading.Thread(target=loop.run_forever, name="orqestra-loop", daemon=True)
            thread.start()
            _loop, _thread = loop, thread

        return _loop


async def _runner(coro: Coroutine[Any, Any, T], context: contextvars.Context) -> T:
    return await asyncio.create_task(coro, context=context)


def run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` to completion on the background loop and return its result.

    Raises:
        RuntimeError: Called from the background loop itself (use ``await`` there).
    """
    loop = _ensure_loop()

    if _thread is threading.current_thread():
        coro.close()

        raise RuntimeError("A synchronous Orqestra call was made from async code running on Orqestra's own loop; use the async method (achat, astream) with await.")

    return asyncio.run_coroutine_threadsafe(_runner(coro, contextvars.copy_context()), loop).result()



class ChatStream:
    """An async iterator of stream events that remembers the final response.

    >>> stream = llm.astream("Write a haiku")
    >>> async for text in stream.text():
    ...     print(text, end="")
    >>> stream.response.usage
    """

    def __init__(self) -> None:
        self._events: AsyncGenerator[StreamEvent, None] | None = None
        self._response: ChatResponse | None = None

    def _attach(self, events: AsyncGenerator[StreamEvent, None]) -> None:
        self._events = events

    def __aiter__(self) -> ChatStream:
        return self

    async def __anext__(self) -> StreamEvent:
        if self._events is None:  # pragma: no cover - set by LLM.astream
            raise StopAsyncIteration

        return await self._events.__anext__()

    @property
    def response(self) -> ChatResponse:
        """The complete response. Available once the stream has been fully read."""
        if self._response is None:
            raise RuntimeError("The stream has not finished: read it to the end (or call collect()) before using .response.")

        return self._response

    @property
    def done(self) -> bool:
        return self._response is not None

    async def text(self) -> AsyncIterator[str]:
        """Only the text pieces."""
        async for event in self:
            if isinstance(event, TextDelta):
                yield event.text

    async def collect(self) -> ChatResponse:
        """Read the rest of the stream and return the final response."""
        async for _ in self:
            pass

        return self.response

    async def aclose(self) -> None:
        if self._events is not None:
            await self._events.aclose()


class SyncChatStream:
    """Synchronous view of a ``ChatStream`` (``for event in llm.stream(...)``)."""

    def __init__(self, inner: ChatStream) -> None:
        self._inner = inner

    def __iter__(self) -> Iterator[StreamEvent]:
        return self

    def __next__(self) -> StreamEvent:
        try:
            return run_sync(self._inner.__anext__())
        except StopAsyncIteration:
            raise StopIteration from None

    @property
    def response(self) -> ChatResponse:
        return self._inner.response

    def text(self) -> Iterator[str]:
        """Only the text pieces."""
        for event in self:
            if isinstance(event, TextDelta):
                yield event.text

    def collect(self) -> ChatResponse:
        for _ in self:
            pass

        return self.response

    def close(self) -> None:
        run_sync(self._inner.aclose())



def replay(response: ChatResponse) -> Iterator[StreamEvent]:
    """Stream events for a response that came from a hook (a cache hit), so callers see a normal stream."""
    yield StreamStart(id=response.id, model=response.model, provider=response.provider, request_id=response.request_id)

    if response.text:
        yield TextDelta(text=response.text)

    for index, call in enumerate(response.tool_calls):
        yield ToolCallStart(index=index, id=call.id, name=call.name)
        yield ToolCallDelta(index=index, arguments=call.arguments_json())

    yield UsageEvent(usage=response.usage)
    yield StreamEnd(finish_reason=response.finish_reason, usage=response.usage)
