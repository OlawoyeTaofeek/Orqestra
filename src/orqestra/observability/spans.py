"""Spans: the run as a tree of timed operations, built from lifecycle events.

One trace is one top-level run (or one plain model call). Inside it:

* ``agent``: an agent's run (the top-level one, or one started by a tool or a handoff target);
* ``llm``: one model call, with tokens, cost, finish reason and a preview of the reply;
* ``tool``: one tool call, with its arguments and a preview of its result; an agent the tool runs sits under it.

Retries, fallbacks, routing, approvals, guardrails, handoffs and budget warnings are recorded as span events on the
span they happened in. The schema is Orqestra's own; exporters translate it (OpenTelemetry, LangSmith, Arize).
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from orqestra.core.events import (
    ApprovalRequested,
    ApprovalResolved,
    BudgetExceeded,
    BudgetWarning,
    Event,
    GuardrailTriggered,
    HandoffOccurred,
    LLMContent,
    LLMFallbackTriggered,
    LLMRequestCompleted,
    LLMRequestFailed,
    LLMRequestStarted,
    LLMRetryScheduled,
    LLMRouted,
    RunCancelled,
    RunCompleted,
    RunFailed,
    RunPaused,
    RunResumed,
    RunStarted,
    StepCompleted,
    StepFailed,
    StepStarted,
    ToolCompleted,
    ToolFailed,
    ToolRequested,
)
from orqestra.observability.redaction import DEFAULT_KEYS, scrub

__all__ = ["CONTENT_KEYS", "CaptureMode", "Span", "SpanBuilder", "SpanEvent", "SpanKind", "SpanStatus"]

CaptureMode = Literal["full", "metadata"]

#: Attributes that hold what was said or passed (prompts, replies, tool arguments and results). ``capture="metadata"``
#: keeps none of them: names, timings, tokens, cost and status only.
CONTENT_KEYS = frozenset({"input", "output", "arguments", "messages", "tool_calls", "reply", "content"})

SpanKind = Literal["agent", "llm", "tool"]
SpanStatus = Literal["running", "ok", "error", "cancelled", "unfinished", "paused"]


class SpanEvent(BaseModel):
    """Something that happened inside a span: a retry, a fallback, an approval, a guardrail, a handoff."""

    name: str
    time: datetime
    attributes: dict[str, Any] = Field(default_factory=dict)


class Span(BaseModel):
    """One timed operation of a run. ``attributes`` holds Orqestra's own keys (see the module docstring)."""

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    run_id: str | None = None
    kind: SpanKind
    name: str
    agent: str | None = None
    start_time: datetime
    end_time: datetime | None = None
    status: SpanStatus = "running"
    error: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    events: list[SpanEvent] = Field(default_factory=list)

    @property
    def duration_ms(self) -> float | None:
        if self.end_time is None:
            return None

        return (self.end_time - self.start_time).total_seconds() * 1000

    @property
    def cost_usd(self) -> float | None:
        value = self.attributes.get("cost_usd")
        return float(value) if isinstance(value, int | float) else None


@dataclass
class _Trace:
    open: dict[str, Span] = field(default_factory=dict)  # spans still running, by id
    known: set[str] = field(default_factory=set)  # every span made in this trace (for parent lookups)
    links: dict[str, str | None] = field(default_factory=dict)  # any context span -> its parent, as seen on events
    requests: dict[str, str] = field(default_factory=dict)  # request id -> its current model-call span id
    attempts: dict[str, int] = field(default_factory=dict)  # request id -> model-call spans opened for it (fallbacks)
    early: dict[str, list[Event]] = field(default_factory=dict)  # notes that came before their model call started


class SpanBuilder:
    """Turns events into spans. ``add`` returns the spans that just ended, ready to export.

    Args:
        redact_keys: Attribute names whose values are always masked.
        max_chars: The longest string kept in an attribute (previews are already short; arguments may not be).
        max_traces: How many traces to keep state for at once (the oldest are dropped past this).
        capture: ``"full"`` keeps prompts, replies, tool arguments and results; ``"metadata"`` keeps none of them.
        max_content_chars: The longest message text kept from a model call's full content (``llm.content``).
    """

    def __init__(
        self,
        *,
        redact_keys: Iterable[str] = DEFAULT_KEYS,
        max_chars: int = 4_000,
        max_traces: int = 1_000,
        capture: CaptureMode = "full",
        max_content_chars: int = 20_000,
    ) -> None:
        if capture not in ("full", "metadata"):
            raise ValueError("capture must be 'full' or 'metadata'.")

        self.redact_keys = tuple(redact_keys)
        self.max_chars = max_chars
        self.max_traces = max_traces
        self.capture = capture
        self.max_content_chars = max_content_chars
        self._traces: OrderedDict[str, _Trace] = OrderedDict()
        self._opened: list[Span] = []

    # ----------------------------------------------------------------- public

    def take_opened(self) -> list[Span]:
        """Copies of the spans opened since the last call (status ``running``), for sinks that show live traces."""
        opened = [span.model_copy(deep=True) for span in self._opened]
        self._opened.clear()

        return opened

    def add(self, event: Event) -> list[Span]:
        """Record ``event``; return the spans it ended (usually none or one)."""
        if event.trace_id is None:
            return []

        trace = self._trace(event.trace_id)

        if event.span_id is not None and event.span_id not in trace.links:
            trace.links[event.span_id] = event.parent_span_id

        ended = self._handle(trace, event)

        if not trace.open and isinstance(event, RunCompleted | RunFailed | RunCancelled | RunPaused):
            self._traces.pop(event.trace_id, None)

        return ended

    def flush(self) -> list[Span]:
        """End every running span as ``unfinished`` (the process is stopping) and return them."""
        ended: list[Span] = []

        for trace in self._traces.values():
            for span in list(trace.open.values()):
                span.status = "unfinished"
                ended.append(self._close(trace, span, span.end_time or span.start_time))

        self._traces.clear()
        self._opened.clear()

        return ended

    @property
    def open_spans(self) -> int:
        return sum(len(trace.open) for trace in self._traces.values())

    # -------------------------------------------------------------- handling

    def _handle(self, trace: _Trace, event: Event) -> list[Span]:
        if isinstance(event, RunStarted):
            self._open(trace, event, event.span_id, event.parent_span_id, "agent", event.agent or event.name or "run",
                       {"input": event.input_preview, "model": event.model, "run_kind": event.kind})
            return []

        if isinstance(event, RunCompleted | RunFailed | RunCancelled | RunPaused):
            return self._end_run(trace, event)

        if isinstance(event, RunResumed):
            span = trace.open.get(event.span_id or "")

            if span is not None:
                self._note(span, event)

            return []

        if isinstance(event, StepStarted) and event.step_type == "agent":
            self._open(trace, event, event.span_id, event.parent_span_id, "agent", event.name or event.agent or "agent", {})
            return []

        if isinstance(event, StepCompleted | StepFailed) and event.step_type == "agent":
            span = trace.open.get(event.span_id or "")

            if span is None:
                return []

            if isinstance(event, StepFailed):
                span.status, span.error = "error", event.error.message

            return [self._close(trace, span, event.timestamp)]

        if isinstance(event, LLMRequestStarted):
            tried = trace.attempts.get(event.request_id, 0)
            trace.attempts[event.request_id] = tried + 1
            ended: list[Span] = []
            failed = trace.open.get(trace.requests.get(event.request_id, ""))

            if failed is not None:  # a fallback: the same request on the next model; the last try failed
                reason = next((note for note in reversed(failed.events) if note.name == "llm.fallback.triggered"), None)
                error = (reason.attributes.get("error") or {}) if reason is not None else {}
                failed.status = "error"
                failed.error = f"{error.get('code', 'failed')}: {error.get('message', '')}".strip(": ") if isinstance(error, dict) else str(error)
                ended.append(self._close(trace, failed, event.timestamp))

            span_id = _derived_id(event.request_id if tried == 0 else f"{event.request_id}:{tried}")
            trace.requests[event.request_id] = span_id
            self._open(trace, event, span_id, event.span_id, "llm", f"{event.provider}:{event.model}", {
                "provider": event.provider, "model": event.model, "message_count": event.message_count,
                "tool_count": event.tool_count, "streaming": event.streaming,
                **({"attempt": tried + 1} if tried else {}),
            })
            opened = trace.open.get(span_id)

            for early in trace.early.pop(event.request_id, []):
                if opened is not None:
                    self._note(opened, early)

            return ended

        if isinstance(event, LLMContent):
            span = trace.open.get(trace.requests.get(event.request_id, ""))

            if span is not None and self.capture == "full":
                content = {"messages": event.messages, "tools_offered": event.tools, "settings": event.settings,
                           "tool_calls": event.tool_calls, "reply": event.output}
                span.attributes.update(scrub({k: v for k, v in content.items() if v not in (None, [], {})}, keys=self.redact_keys, max_chars=self.max_content_chars))

            return []

        if isinstance(event, LLMRequestCompleted | LLMRequestFailed):
            return self._end_model_call(trace, event)

        if isinstance(event, LLMRetryScheduled | LLMFallbackTriggered | LLMRouted):
            span = trace.open.get(trace.requests.get(event.request_id, ""))

            if span is not None:
                self._note(span, event)
            elif event.request_id:  # routing is decided before the call starts: keep it for that span
                trace.early.setdefault(event.request_id, []).append(event)

            return []

        if isinstance(event, ToolRequested):
            self._open(trace, event, event.span_id, event.parent_span_id, "tool", event.tool_name, {
                "tool_name": event.tool_name, "call_id": event.call_id, "arguments": event.arguments,
                "arguments_valid": event.arguments_valid,
            })
            return []

        if isinstance(event, ToolFailed):
            span = trace.open.get(event.span_id or "")

            if span is not None:
                self._note(span, event)

            return []

        if isinstance(event, ToolCompleted):
            span = trace.open.get(event.span_id or "")

            if span is None:
                return []

            span.attributes.update(self._clean({"output": event.result_preview, "is_error": event.is_error, "cached": event.cached}))

            if event.cost_usd is not None:
                span.attributes["cost_usd"] = event.cost_usd
            span.status = "error" if event.is_error else "ok"

            if event.is_error:
                span.error = event.result_preview

            return [self._close(trace, span, event.timestamp)]

        if isinstance(event, HandoffOccurred | ApprovalRequested | ApprovalResolved | GuardrailTriggered | BudgetWarning | BudgetExceeded):
            span = self._nearest_open(trace, event.span_id)

            if span is not None:
                self._note(span, event)

        return []

    def _end_run(self, trace: _Trace, event: RunCompleted | RunFailed | RunCancelled | RunPaused) -> list[Span]:
        span = trace.open.get(event.span_id or "")
        ended: list[Span] = []

        if span is None:
            return ended

        if isinstance(event, RunCompleted):
            span.status = "ok"
            span.attributes.update(self._clean({"output": event.output_preview, "iterations": event.iterations}))
        elif isinstance(event, RunFailed):
            span.status, span.error = "error", f"{event.error.type}: {event.error.message}"
        elif isinstance(event, RunPaused):
            span.status = "paused"
            span.attributes["waiting_for"] = event.approval_id
        else:
            span.status, span.error = "cancelled", event.reason

        for other in list(trace.open.values()):  # anything still running under a finished run did not finish
            if other is not span:
                other.status = "paused" if isinstance(event, RunPaused) else "unfinished"
                ended.append(self._close(trace, other, event.timestamp))

        ended.append(self._close(trace, span, event.timestamp))

        return ended

    def _end_model_call(self, trace: _Trace, event: LLMRequestCompleted | LLMRequestFailed) -> list[Span]:
        span = trace.open.get(trace.requests.pop(event.request_id, ""))
        trace.attempts.pop(event.request_id, None)
        trace.early.pop(event.request_id, None)

        if span is None:
            return []

        if isinstance(event, LLMRequestFailed):
            span.status, span.error = "error", f"{event.error.code}: {event.error.message}"
            span.attributes["attempts"] = event.attempts
            return [self._close(trace, span, event.timestamp)]

        usage = event.usage
        values: dict[str, Any] = {
            "finish_reason": str(event.finish_reason), "output": event.response_preview, "attempts": event.attempts,
            "fallback_used": event.fallback_used, "latency_ms": event.latency_ms,
        }

        if usage is not None:
            values.update(
                input_tokens=usage.input_tokens, output_tokens=usage.output_tokens, total_tokens=usage.total_tokens,
                cached_input_tokens=usage.cached_input_tokens, reasoning_tokens=usage.reasoning_tokens,
                cost_usd=usage.cost_usd,  # None stays None: an unknown price is not zero
            )
            hosted = usage.provider_data.get("hosted_tool_calls")

            if isinstance(hosted, dict) and hosted:
                values["hosted_tool_calls"] = dict(hosted)

        if event.provider and event.model:
            values.update(provider=event.provider, model=event.model)

        span.attributes.update(self._clean(values))
        span.status = "ok"

        return [self._close(trace, span, event.timestamp)]

    # --------------------------------------------------------------- helpers

    def _trace(self, trace_id: str) -> _Trace:
        trace = self._traces.get(trace_id)

        if trace is None:
            trace = self._traces[trace_id] = _Trace()

            while len(self._traces) > self.max_traces:
                self._traces.popitem(last=False)
        else:
            self._traces.move_to_end(trace_id)

        return trace

    def _open(self, trace: _Trace, event: Event, span_id: str | None, parent: str | None, kind: SpanKind, name: str, attributes: dict[str, Any]) -> None:
        if span_id is None or event.trace_id is None:
            return

        if event.session_id is not None:
            attributes = {**attributes, "session_id": event.session_id}

        trace.known.add(span_id)
        span = Span(
            trace_id=event.trace_id, span_id=span_id, parent_span_id=self._resolve(trace, parent), run_id=event.run_id,
            kind=kind, name=name, agent=event.agent, start_time=event.timestamp, attributes=self._clean(attributes),
        )
        trace.open[span_id] = span
        self._opened.append(span)

    def _resolve(self, trace: _Trace, parent: str | None) -> str | None:
        """The nearest span that is part of the trace: context spans with no span of their own are skipped."""
        seen: set[str] = set()

        while parent is not None and parent not in trace.known and parent not in seen:
            seen.add(parent)
            parent = trace.links.get(parent)

        return parent if parent in trace.known else None

    def _nearest_open(self, trace: _Trace, span_id: str | None) -> Span | None:
        seen: set[str] = set()

        while span_id is not None and span_id not in seen:
            if span_id in trace.open:
                return trace.open[span_id]

            seen.add(span_id)
            span_id = trace.links.get(span_id)

        return None

    def _close(self, trace: _Trace, span: Span, at: datetime) -> Span:
        trace.open.pop(span.span_id, None)
        span.end_time = max(at, span.start_time)

        if span.status == "running":
            span.status = "ok"

        return span

    def _note(self, span: Span, event: Event) -> None:
        data = event.model_dump(
            mode="json",
            exclude={"event_id", "type", "timestamp", "schema_version", "run_id", "trace_id", "span_id", "parent_span_id", "session_id", "agent", "sequence", "step_id", "attributes", "decision"},
            exclude_none=True,
        )

        if isinstance(event, ApprovalResolved):
            data["decision"] = event.decision
        elif isinstance(event, LLMRouted):  # "why this model": the order, the strategy and the reason, not every estimate
            data["routing"] = {"strategy": event.decision.strategy, "chain": list(event.decision.chain), "reason": event.decision.reason}

        span.events.append(SpanEvent(name=event.type, time=event.timestamp, attributes=self._clean(data)))

    def _clean(self, values: dict[str, Any]) -> dict[str, Any]:
        kept = {key: value for key, value in values.items() if value is not None or key == "cost_usd"}

        if self.capture == "metadata" and CONTENT_KEYS & kept.keys():
            kept = {key: value for key, value in kept.items() if key not in CONTENT_KEYS}
            kept["content_state"] = "not_stored"

        long = {key: value for key, value in kept.items() if key == "arguments"}  # tool arguments (code, queries) are content: kept whole
        cleaned: dict[str, Any] = scrub({k: v for k, v in kept.items() if k not in long}, keys=self.redact_keys, max_chars=self.max_chars)

        if long:
            cleaned.update(scrub(long, keys=self.redact_keys, max_chars=self.max_content_chars))

        return cleaned


def _derived_id(text: str) -> str:
    """A stable 16-hex span id for something that has its own id (a model request)."""
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    return digest if digest.strip("0") else "0000000000000001"


def dumps_attributes(values: dict[str, Any]) -> str:
    return json.dumps(values, ensure_ascii=False, default=str)
