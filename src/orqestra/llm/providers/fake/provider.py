# src/orqestra/llm/providers/fake/provider.py
"""``FakeProvider``: a scripted provider for tests, demos and offline development.

It never touches the network. Tell it what to answer, then check what it was asked::

    fake = FakeProvider([
        "Hello!",                                              # a plain reply
        Reply.tool("get_weather", city="Lagos"),               # asks for a tool call
        RateLimitError("slow down"),                           # raises
        Reply("partial", fail_after=1, error=ConnectionError()),  # a stream that breaks
    ])
    llm = LLM("fake:any-model", providers={"fake": fake})
    llm.chat("hi").text          # "Hello!"
    fake.requests[0].messages    # what the client sent

Replies are used in order. After the script runs out it answers ``default_reply``.
A reply may also be a function ``(request) -> Reply | str`` for dynamic behaviour.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from orqestra.core.blocks import ToolCall
from orqestra.core.errors import StreamInterruptedError
from orqestra.core.events import (
    StreamEnd,
    StreamEvent,
    StreamStart,
    TextDelta,
    ToolCallDelta,
    ToolCallStart,
    UsageEvent,
)
from orqestra.core.messages import AIMessage
from orqestra.core.types import ChatRequest, ChatResponse, FinishReason
from orqestra.core.usage import Usage
from orqestra.llm.providers._base.base import BaseProvider

__all__ = ["FakeProvider", "Reply"]


@dataclass(slots=True)
class Reply:
    """One scripted answer.

    Attributes:
        text: Reply text.
        tool_calls: Tool calls the "model" asks for.
        finish_reason: Defaults to ``tool_calls`` when there are calls, else ``stop``.
        usage: Token usage; estimated from the text length when omitted.
        error: Raise this instead of answering. With ``fail_after`` the error is raised
            after that many stream chunks (a stream that breaks midway).
        fail_after: See ``error``.
    """

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: FinishReason | None = None
    usage: Usage | None = None
    error: BaseException | None = None
    fail_after: int | None = None

    @classmethod
    def tool(cls, name: str, /, **arguments: Any) -> Reply:
        """A reply that asks for one tool call."""
        return cls(tool_calls=[ToolCall(name=name, arguments=arguments)])

    @classmethod
    def tools(cls, *calls: tuple[str, dict[str, Any]]) -> Reply:
        """A reply that asks for several tool calls at once."""
        return cls(tool_calls=[ToolCall(name=name, arguments=args) for name, args in calls])


ReplyLike = Reply | str | BaseException | ChatResponse | Callable[[ChatRequest], "Reply | str"]


class FakeProvider(BaseProvider):
    """Answers from a script and records every request.

    Args:
        replies: The script (see the module docstring).
        default_reply: Used once the script is exhausted.
        chunk_size: Characters per ``TextDelta`` when streaming.
        name: Provider name (default ``"fake"``).

    Attributes:
        requests: Every ``ChatRequest`` received, in order.
    """

    default_name = "fake"
    default_base_url = "http://fake.invalid"
    requires_api_key = False

    def __init__(
        self,
        replies: Iterable[ReplyLike] = (),
        *,
        default_reply: str = "ok",
        chunk_size: int = 5,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._script: list[ReplyLike] = list(replies)
        self.default_reply = default_reply
        self.chunk_size = max(1, chunk_size)
        self.requests: list[ChatRequest] = []

    def add(self, *replies: ReplyLike) -> FakeProvider:
        """Append replies to the script."""
        self._script.extend(replies)

        return self

    @property
    def calls(self) -> int:
        return len(self.requests)

    # --------------------------------------------------------------- script
    def _next(self, request: ChatRequest) -> Reply | ChatResponse:
        self.requests.append(request)
        item: ReplyLike = self._script.pop(0) if self._script else self.default_reply

        if callable(item) and not isinstance(item, (Reply, ChatResponse)):
            item = item(request)

        if isinstance(item, BaseException):
            return Reply(error=item)

        if isinstance(item, str):
            return Reply(item)

        return item

    def _response(self, request: ChatRequest, reply: Reply | ChatResponse) -> ChatResponse:
        if isinstance(reply, ChatResponse):
            return reply

        if reply.error is not None and reply.fail_after is None:
            raise reply.error

        finish: FinishReason = reply.finish_reason or ("tool_calls" if reply.tool_calls else "stop")
        sent = sum(len(m.text) for m in request.messages)
        usage = reply.usage or Usage(input_tokens=sent // 4 + 1, output_tokens=len(reply.text) // 4 + 1)

        return ChatResponse(
            id="fake-" + request.request_id,
            request_id=request.request_id,
            model=self.require_model(request),
            provider=self.name,
            message=AIMessage(reply.text, tool_calls=reply.tool_calls),
            finish_reason=finish,
            usage=usage,
        )

    # ------------------------------------------------------------- contract
    async def chat(self, request: ChatRequest) -> ChatResponse:
        return self._response(request, self._next(request))

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        reply = self._next(request)

        if isinstance(reply, ChatResponse):
            response = reply
        else:
            response = self._response(request, reply)

        failure = reply.error if isinstance(reply, Reply) else None
        limit = reply.fail_after if isinstance(reply, Reply) else None
        yield StreamStart(id=response.id, model=response.model, provider=self.name, request_id=request.request_id)
        emitted = 0
        text = response.text
        shown = ""

        for start in range(0, len(text), self.chunk_size):
            if failure is not None and limit is not None and emitted >= limit:
                raise StreamInterruptedError(str(failure) or "stream broke", partial_text=shown, provider=self.name) from failure

            piece = text[start : start + self.chunk_size]
            shown += piece
            emitted += 1

            yield TextDelta(text=piece)

        for index, call in enumerate(response.tool_calls):
            yield ToolCallStart(index=index, id=call.id, name=call.name)
            yield ToolCallDelta(index=index, arguments=call.arguments_json())

        if failure is not None and limit is not None and emitted >= limit:
            raise StreamInterruptedError(str(failure) or "stream broke", partial_text=shown, provider=self.name) from failure

        yield UsageEvent(usage=response.usage)
        yield StreamEnd(finish_reason=response.finish_reason, usage=response.usage)
