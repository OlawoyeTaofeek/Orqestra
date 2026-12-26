# src/orqestra/llm/providers/openai/responses_stream.py
"""Responses API server-sent events -> Orqestra stream events.

Every event is a JSON object with a ``type`` such as ``response.output_text.delta``. Output items are numbered by
``output_index``; Orqestra numbers text and reasoning segments by that index and tool calls by their own counter.
A reasoning item's id and encrypted content arrive with ``response.output_item.done`` and are emitted as the
signature and data of a ``ReasoningDelta`` (the same shape the non-streaming path builds).

The stream ends with ``response.completed`` (or ``response.incomplete`` / ``response.failed``); a stream that closes
without one is reported as interrupted.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Any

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
    RefusalDelta,
    StreamEnd,
    StreamEvent,
    StreamRaw,
    StreamStart,
    TextDelta,
    ToolCallDelta,
    ToolCallStart,
    UsageEvent,
)
from orqestra.core.usage import Usage
from orqestra.llm.providers.openai.responses_translate import (
    citation_from,
    count_searches,
    finish_from_response,
    usage_from_openai,
)
from orqestra.llm.pricing import with_hosted_calls

__all__ = ["translate_stream"]

_TERMINAL = ("response.completed", "response.incomplete", "response.failed")


def _raise(info: Mapping[str, Any], *, provider: str, model: str) -> OrqestraError:
    return error_from_response(
        str(info.get("message") or "stream error"),
        code=str(info["code"]) if info.get("code") else None,
        provider=provider,
        model=model,
    )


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
        ProviderError: An ``error`` event, or ``response.failed``, before any output.
        StreamInterruptedError: The stream broke, or ended without a terminal event, after it had started.
    """
    started = False
    done: Mapping[str, Any] | None = None
    tool_index: dict[int, int] = {}  # output_index -> tool-call counter
    summary_part: dict[int, int] = {}  # output_index -> summary part being streamed
    saw_call = False
    refused = False
    text_so_far: list[str] = []

    try:
        async for event in chunks:
            kind = str(event.get("type") or "")

            if kind == "error":
                raise _raise(event, provider=provider, model=model)

            if not started:
                started = True
                response = event.get("response") or {}
                lowered = {k.lower(): v for k, v in headers.items()}

                yield StreamStart(
                    id=response.get("id"),
                    model=str(response.get("model") or model),
                    provider=provider,
                    request_id=lowered.get("x-request-id") or request_id,
                )

            if kind == "response.created":
                continue

            index = int(event.get("output_index") or 0)

            if kind == "response.output_item.added":
                item = event.get("item") or {}

                if item.get("type") == "function_call":
                    saw_call = True
                    tool_index[index] = len(tool_index)

                    yield ToolCallStart(
                        index=tool_index[index],
                        id=item.get("call_id"),
                        name=item.get("name"),
                    )
                elif item.get("type") not in ("message", "reasoning"):
                    yield StreamRaw(data=dict(event))
            elif kind == "response.output_text.delta":
                text = str(event.get("delta") or "")
                text_so_far.append(text)

                yield TextDelta(text=text, index=index)
            elif kind == "response.refusal.delta":
                refused = True

                yield RefusalDelta(text=str(event.get("delta") or ""))
            elif kind == "response.function_call_arguments.delta":
                if index in tool_index:
                    yield ToolCallDelta(
                        index=tool_index[index], arguments=str(event.get("delta") or "")
                    )
            elif kind in (
                "response.reasoning_summary_text.delta",
                "response.reasoning_text.delta",
            ):
                part = int(
                    event.get("summary_index") or event.get("content_index") or 0
                )
                gap = (
                    "\n\n"
                    if index in summary_part and summary_part[index] != part
                    else ""
                )
                summary_part[index] = part

                yield ReasoningDelta(
                    text=gap + str(event.get("delta") or ""), index=index
                )
            elif kind == "response.output_text.annotation.added":
                annotation = event.get("annotation")
                found = (
                    citation_from(annotation)
                    if isinstance(annotation, Mapping)
                    else None
                )

                if found is not None:
                    yield CitationDelta(citation=found)
            elif kind == "response.output_item.done":
                item = event.get("item") or {}

                if item.get("type") == "reasoning" and item.get("id"):
                    yield ReasoningDelta(
                        index=index,
                        signature=str(item["id"]),
                        data=item.get("encrypted_content") or None,
                    )
                elif item.get("type") not in ("message", "function_call", "reasoning"):
                    yield StreamRaw(data=dict(event))
            elif kind in _TERMINAL:
                response = event.get("response") or {}

                if kind == "response.failed" or response.get("status") == "failed":
                    raise _raise(
                        response.get("error") or {}, provider=provider, model=model
                    )

                done = response
            # Everything else (in_progress, content_part.*, *.done of text/arguments, hosted-tool progress) carries
            # nothing the neutral events need.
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

    if done is None:
        raise StreamInterruptedError(
            f"{provider} stream ended without response.completed.",
            partial_text="".join(text_so_far),
            provider=provider,
            model=model,
        )

    final: Usage = with_hosted_calls(usage_from_openai(done.get("usage")), "openai", "web_search", count_searches(done))
    details = done.get("incomplete_details")
    reason = details.get("reason") if isinstance(details, Mapping) else None
    status = done.get("status")

    yield UsageEvent(usage=final, cumulative=True)
    yield StreamEnd(
        finish_reason=finish_from_response(
            status if isinstance(status, str) else None,
            reason if isinstance(reason, str) else None,
            has_tool_calls=saw_call,
            refused=refused and not saw_call,
        ),
        usage=final,
        provider_data={
            k: done[k]
            for k in ("status", "incomplete_details", "service_tier")
            if done.get(k) is not None
        },
    )
