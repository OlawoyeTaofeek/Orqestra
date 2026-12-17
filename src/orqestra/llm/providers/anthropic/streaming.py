# src/orqestra/llm/providers/anthropic/streaming.py
"""Anthropic's server-sent events -> Orqestra stream events.

Anthropic numbers every content block (text, thinking, tool use) in one sequence. Orqestra numbers
text/reasoning segments by that block index and tool calls by their own counter, so ``ToolCallStart.index``
counts tool calls only.

Server-tool blocks (web search ...) are passed through as ``StreamRaw`` for now; the non-streaming path
keeps them as ``ProviderPart`` blocks.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Any

from orqestra.core.blocks import Citation
from orqestra.core.errors import (
    InvalidResponseError,
    OrqestraError,
    StreamInterruptedError,
    error_from_exception,
    error_from_response,
)
from orqestra.core.events import (
    CitationDelta,
    ReasoningDelta,
    StreamEnd,
    StreamEvent,
    StreamRaw,
    StreamStart,
    TextDelta,
    ToolCallDelta,
    ToolCallStart,
    UsageEvent,
)
from orqestra.core.types import FinishReason
from orqestra.core.usage import Usage
from orqestra.llm.providers.anthropic.translate import (
    citation_from,
    stop_reason_to_finish,
    usage_from_anthropic,
)

__all__ = ["translate_stream"]


async def translate_stream(
    chunks: AsyncIterator[dict[str, Any]],
    *,
    provider: str,
    model: str,
    request_id: str,
    headers: Mapping[str, str],
) -> AsyncIterator[StreamEvent]:
    """Turn parsed SSE ``data`` objects into stream events.

    Args:
        chunks: The decoded ``data:`` JSON objects, in order.
        provider, model, request_id: For events and errors.
        headers: Response headers once the stream opened (a live mapping; read at the first event).

    Raises:
        ProviderError: An ``error`` event before any output (``overloaded_error`` becomes ``ServiceUnavailableError`` ...).
        StreamInterruptedError: The stream broke, or ended without ``message_stop``, after it had started.
    """
    started = False
    finished = False
    kinds: dict[int, str] = {}  # block index -> "text" | "thinking" | "tool" | "other"
    tool_index: dict[int, int] = {}  # block index -> tool-call counter
    usage_raw: dict[str, Any] = {}
    stop_reason: str | None = None
    saw_tool = False
    text_so_far: list[str] = []

    try:
        async for chunk in chunks:
            kind = chunk.get("type")

            if kind == "error":
                error = chunk.get("error")
                info = error if isinstance(error, Mapping) else {}

                raise error_from_response(
                    str(info.get("message") or "stream error"),
                    code=str(info["type"]) if info.get("type") else None,
                    provider=provider,
                    model=model,
                    request_id=chunk.get("request_id"),
                )

            if kind == "ping":
                continue

            if kind == "message_start":
                message = chunk.get("message") or {}
                started = True
                lowered = {k.lower(): v for k, v in headers.items()}
                usage_raw.update(message.get("usage") or {})

                yield StreamStart(
                    id=message.get("id"),
                    model=str(message.get("model") or model),
                    provider=provider,
                    request_id=lowered.get("request-id") or request_id,
                )
                yield UsageEvent(usage=usage_from_anthropic(usage_raw), cumulative=True)
            elif kind == "content_block_start":
                index = int(chunk.get("index", 0))
                block = chunk.get("content_block") or {}
                block_type = block.get("type")

                if block_type == "text":
                    kinds[index] = "text"

                    if block.get("text"):
                        text_so_far.append(block["text"])

                        yield TextDelta(text=block["text"], index=index)
                elif block_type == "thinking":
                    kinds[index] = "thinking"
                elif block_type == "redacted_thinking":
                    kinds[index] = "thinking"

                    yield ReasoningDelta(
                        index=index, redacted=True, data=str(block.get("data") or "")
                    )
                elif block_type == "tool_use":
                    kinds[index] = "tool"
                    tool_index[index] = len(tool_index)
                    saw_tool = True

                    yield ToolCallStart(
                        index=tool_index[index],
                        id=block.get("id"),
                        name=block.get("name"),
                    )
                else:
                    kinds[index] = "other"

                    yield StreamRaw(data=dict(chunk))
            elif kind == "content_block_delta":
                index = int(chunk.get("index", 0))
                delta = chunk.get("delta") or {}
                delta_type = delta.get("type")

                if delta_type == "text_delta":
                    text_so_far.append(str(delta.get("text") or ""))

                    yield TextDelta(text=str(delta.get("text") or ""), index=index)
                elif delta_type == "thinking_delta":
                    yield ReasoningDelta(
                        text=str(delta.get("thinking") or ""), index=index
                    )
                elif delta_type == "signature_delta":
                    yield ReasoningDelta(
                        index=index, signature=str(delta.get("signature") or "")
                    )
                elif delta_type == "input_json_delta":
                    if index in tool_index:
                        yield ToolCallDelta(
                            index=tool_index[index],
                            arguments=str(delta.get("partial_json") or ""),
                        )
                    else:
                        yield StreamRaw(data=dict(chunk))
                elif delta_type == "citations_delta":
                    citation = delta.get("citation")

                    if isinstance(citation, Mapping):
                        found: Citation = citation_from(citation)

                        yield CitationDelta(citation=found)
                else:
                    yield StreamRaw(data=dict(chunk))
            elif kind == "content_block_stop":
                continue
            elif kind == "message_delta":
                delta = chunk.get("delta") or {}
                stop_reason = delta.get("stop_reason") or stop_reason
                usage_raw.update(chunk.get("usage") or {})

                yield UsageEvent(usage=usage_from_anthropic(usage_raw), cumulative=True)
            elif kind == "message_stop":
                finished = True
            else:
                yield StreamRaw(data=dict(chunk))
    except OrqestraError as exc:
        if started and not isinstance(exc, StreamInterruptedError):
            raise StreamInterruptedError(
                f"{provider} stream ended early: {exc}",
                partial_text="".join(text_so_far),
                provider=provider,
                model=model,
                retryable=getattr(exc, "retryable", None),
            ) from exc

        raise
    except Exception as exc:
        error = error_from_exception(exc, provider=provider, model=model)

        if started:
            raise StreamInterruptedError(
                f"{provider} stream ended early: {error}",
                partial_text="".join(text_so_far),
                provider=provider,
                model=model,
            ) from exc

        raise error from exc

    if not started:
        raise InvalidResponseError(
            f"{provider} sent an empty stream.", provider=provider, model=model
        )

    if not finished:
        raise StreamInterruptedError(
            f"{provider} stream ended without message_stop.",
            partial_text="".join(text_so_far),
            provider=provider,
            model=model,
        )

    final: Usage = usage_from_anthropic(usage_raw)
    reason: FinishReason = stop_reason_to_finish(stop_reason, has_tool_calls=saw_tool)

    yield StreamEnd(
        finish_reason=reason,
        usage=final,
        provider_data={"stop_reason": stop_reason} if stop_reason else {},
    )
