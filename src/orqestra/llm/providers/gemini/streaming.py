# src/orqestra/llm/providers/gemini/streaming.py
"""Gemini's ``streamGenerateContent?alt=sse`` chunks -> Orqestra stream events.

Every chunk is a (partial) ``GenerateContentResponse``. Text and thought-summary parts arrive as deltas; a function
call arrives whole, so it becomes one ``ToolCallStart`` and one ``ToolCallDelta`` holding the complete JSON.
``usageMetadata`` is cumulative. The stream carries no end marker: the chunk with a ``finishReason`` is the last
one, and a stream that closes without one is reported as interrupted.

A thought signature is emitted as a signature-only ``ReasoningDelta`` so the next turn can send it back.
"""

from __future__ import annotations

import json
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
from orqestra.llm.providers.gemini.translate import (
    citations_from,
    finish_from_gemini,
    usage_from_gemini,
)
from orqestra.llm.pricing import with_hosted_calls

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
        ProviderError: An error object before any output.
        StreamInterruptedError: The stream broke, or ended without a ``finishReason``, after it had started.
    """
    started = False
    reason: str | None = None
    saw_call = False
    calls = 0
    segment = -1
    segment_kind = ""
    usage_raw: dict[str, Any] = {}
    text_so_far: list[str] = []
    blocked: Mapping[str, Any] | None = None
    grounding_done = False
    searches = 0

    def open_segment(kind: str) -> int:
        nonlocal segment, segment_kind

        if kind != segment_kind:
            segment += 1
            segment_kind = kind

        return max(segment, 0)

    try:
        async for chunk in chunks:
            error = chunk.get("error")

            if isinstance(error, Mapping):
                raise error_from_response(
                    str(error.get("message") or "stream error"),
                    status_code=error.get("code")
                    if isinstance(error.get("code"), int)
                    else None,
                    code=str(error["status"]) if error.get("status") else None,
                    provider=provider,
                    model=model,
                )

            if not started:
                started = True
                lowered = {k.lower(): v for k, v in headers.items()}

                yield StreamStart(
                    id=chunk.get("responseId"),
                    model=str(chunk.get("modelVersion") or model),
                    provider=provider,
                    request_id=lowered.get("x-goog-request-id") or request_id,
                )

            feedback = chunk.get("promptFeedback")

            if isinstance(feedback, Mapping) and feedback.get("blockReason"):
                blocked = feedback

            meta = chunk.get("usageMetadata")

            if isinstance(meta, Mapping) and meta:
                usage_raw = dict(meta)

                yield UsageEvent(usage=usage_from_gemini(usage_raw), cumulative=True)

            candidates = chunk.get("candidates") or []
            candidate = (
                candidates[0]
                if candidates and isinstance(candidates[0], Mapping)
                else {}
            )

            for part in (candidate.get("content") or {}).get("parts") or []:
                if not isinstance(part, Mapping):
                    continue

                signature = part.get("thoughtSignature")
                call = part.get("functionCall")

                if isinstance(call, Mapping):
                    saw_call = True
                    arguments = call.get("args")

                    if signature:
                        yield ReasoningDelta(
                            index=open_segment("signature"), signature=str(signature)
                        )
                        segment_kind = ""

                    yield ToolCallStart(
                        index=calls, id=call.get("id"), name=call.get("name")
                    )
                    yield ToolCallDelta(
                        index=calls,
                        arguments=json.dumps(
                            arguments if isinstance(arguments, Mapping) else {}
                        ),
                    )

                    calls += 1
                elif part.get("thought") is True:
                    index = open_segment("thought")

                    yield ReasoningDelta(text=str(part.get("text") or ""), index=index)

                    if signature:
                        yield ReasoningDelta(index=index, signature=str(signature))
                elif "text" in part:
                    text = str(part.get("text") or "")
                    index = open_segment("text")

                    if signature:
                        yield ReasoningDelta(
                            index=open_segment("signature"), signature=str(signature)
                        )

                        index = open_segment("text")

                    if text:
                        text_so_far.append(text)

                        yield TextDelta(text=text, index=index)
                else:
                    yield StreamRaw(data=dict(part))

            grounding = candidate.get("groundingMetadata")

            if isinstance(grounding, Mapping):
                searches = max(searches, len(grounding.get("webSearchQueries") or []))

            if isinstance(grounding, Mapping) and not grounding_done:
                found = citations_from(grounding)

                if found:
                    grounding_done = True

                    for citation in found:
                        yield CitationDelta(citation=citation)

            if candidate.get("finishReason"):
                reason = str(candidate["finishReason"])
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

    if reason is None and blocked is None:
        raise StreamInterruptedError(
            f"{provider} stream ended without a finishReason.",
            partial_text="".join(text_so_far),
            provider=provider,
            model=model,
        )

    final: Usage = with_hosted_calls(usage_from_gemini(usage_raw), "gemini", "web_search", searches)
    finish: FinishReason = (
        "content_filter"
        if reason is None
        else finish_from_gemini(reason, has_tool_calls=saw_call)
    )
    data: dict[str, Any] = {}

    if reason:
        data["finishReason"] = reason

    if blocked is not None:
        data["promptFeedback"] = dict(blocked)

    yield StreamEnd(finish_reason=finish, usage=final, provider_data=data)
