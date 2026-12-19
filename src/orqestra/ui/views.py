"""What the trace UI shows, built from the local trace store.

The store keeps three span kinds (``agent``, ``llm``, ``tool``) and records approvals, handoffs and guardrails as
events on the span they happened in. The UI draws those three as spans of their own (``approval``, ``handoff``,
``guardrail``), so a waiting approval shows as a bar on the timeline. Nothing here is invented: every value comes
from a stored span or event, and what was not stored (``capture="metadata"``) is shown as not stored.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from orqestra.observability.exporters.sqlite import ProjectSummary, Score, SQLiteTraceStore, TraceSummary
from orqestra.observability.spans import Span, SpanEvent

__all__ = ["project_view", "session_views", "stats_view", "trace_row", "trace_view"]

_SHOWN_ELSEWHERE = {
    "input", "output", "messages", "reply", "tool_calls", "arguments", "tools_offered", "input_tokens", "output_tokens",
    "cost_usd", "project", "environment", "tags", "project_description", "session_id",
}
_LEVEL = {
    "llm.retry.scheduled": "warn", "llm.fallback.triggered": "warn", "budget.warning": "warn", "tool.failed": "warn",
    "budget.exceeded": "error", "llm.routed": "info", "run.resumed": "info",
}


def project_view(project: ProjectSummary) -> dict[str, Any]:
    return project.model_dump(mode="json")


def trace_row(summary: TraceSummary) -> dict[str, Any]:
    """One line of the trace list."""
    row = summary.model_dump(mode="json")
    row["duration_ms"] = summary.duration_ms

    if summary.status == "running":  # still going: its latency so far, not just its finished parts
        row["duration_ms"] = _ms(max(datetime.now(UTC) - summary.start_time, timedelta(0)))
    row["input"] = _short(summary.input, 400)
    row["output"] = _short(summary.output, 400)
    return row


def trace_view(store: SQLiteTraceStore, trace_id: str) -> dict[str, Any]:
    """One trace: its summary, its spans in tree order (with approvals, handoffs and guardrails drawn as spans), and
    its scores. Raises ``KeyError`` for an unknown trace."""
    full = store.resolve(trace_id)
    spans = store.spans(full)

    if not spans:
        raise KeyError(f"No trace {trace_id!r}.")

    summary = store.summary(full)
    now = datetime.now(UTC)  # a span still running is drawn up to now, so its bar grows while the run goes on
    start = min(span.start_time for span in spans)
    end = max(_end(span, now) for span in spans)
    shown: list[dict[str, Any]] = []

    for span in spans:
        view = _span_view(span, start, now)
        shown.append(view)
        shown.extend(_event_spans(span, view, start))

    return {
        "trace": trace_row(summary),
        "spans": shown,
        "total_ms": _ms(end - start),
        "scores": [_score(score) for score in store.scores(full)],
    }


def session_views(store: SQLiteTraceStore, *, project: str | None = None) -> list[dict[str, Any]]:
    return store.sessions(project=project)


def stats_view(store: SQLiteTraceStore, *, project: str | None = None, recent: int = 500) -> dict[str, Any]:
    """Cost, tokens, latency and errors: per model, tool and agent, and over time (from the latest ``recent``
    traces)."""
    usage = store.usage(project=project)
    traces = store.traces(recent, project=project)
    durations = sorted(t.duration_ms for t in traces if t.duration_ms is not None and t.status != "running")
    by_day: dict[str, dict[str, Any]] = {}

    for trace in traces:
        day = by_day.setdefault(trace.start_time.date().isoformat(), {"day": trace.start_time.date().isoformat(), "traces": 0, "errors": 0, "cost_usd": 0.0, "tokens": 0})
        day["traces"] += 1
        day["errors"] += trace.status == "error"
        day["cost_usd"] += trace.cost_usd or 0.0
        day["tokens"] += trace.input_tokens + trace.output_tokens

    priced = [t.cost_usd for t in traces if t.cost_usd is not None]

    return {
        "traces": len(traces),
        "errors": sum(t.status == "error" for t in traces),
        "cost_usd": sum(priced) if priced else None,
        "unpriced_calls": sum(t.unpriced_calls for t in traces),
        "tokens": sum(t.input_tokens + t.output_tokens for t in traces),
        "latency_ms": {"p50": _percentile(durations, 0.5), "p95": _percentile(durations, 0.95), "max": durations[-1] if durations else None},
        "models": [row for row in usage if row["kind"] == "llm"],
        "tools": [row for row in usage if row["kind"] == "tool"],
        "agents": [row for row in usage if row["kind"] == "agent"],
        "days": sorted(by_day.values(), key=lambda day: day["day"]),
    }


# ------------------------------------------------------------------ spans


def _end(span: Span, now: datetime) -> datetime:
    if span.end_time is not None:
        return span.end_time

    return max(now, span.start_time) if span.status == "running" else span.start_time


def _span_view(span: Span, start: datetime, now: datetime) -> dict[str, Any]:
    attributes = span.attributes
    kind = "model" if span.kind == "llm" else span.kind
    view: dict[str, Any] = {
        "id": span.span_id,
        "parent": span.parent_span_id,
        "kind": kind,
        "name": span.name,
        "agent": span.agent,
        "start_ms": _ms(span.start_time - start),
        "duration_ms": _ms(_end(span, now) - span.start_time),
        "status": span.status,
        "error": span.error,
        "input_tokens": span.attributes.get("input_tokens"),
        "output_tokens": span.attributes.get("output_tokens"),
        "cost_usd": span.cost_usd,
        "content_stored": attributes.get("content_state") != "not_stored",
        "attributes": {key: value for key, value in attributes.items() if key not in _SHOWN_ELSEWHERE},
        "events": [_event(event, start) for event in span.events if not _drawn_as_span(event)],
    }

    if span.kind == "llm":
        view["model"] = f"{attributes['provider']}:{attributes['model']}" if attributes.get("provider") and attributes.get("model") else span.name
        view["input"] = [_message(message) for message in attributes.get("messages", []) if isinstance(message, dict)]
        view["tools_offered"] = attributes.get("tools_offered", [])
        reply = attributes.get("reply", attributes.get("output"))
        calls = attributes.get("tool_calls") or []
        view["output"] = ([{"role": "assistant", "text": reply}] if reply else []) + [
            {"role": "assistant", "call": {"name": call.get("name"), "arguments": call.get("arguments")}} for call in calls if isinstance(call, dict)
        ]
        view["routing"] = _routing(span, start)
    elif span.kind == "tool":
        view["input"] = [{"role": "data", "json": attributes["arguments"]}] if "arguments" in attributes else []
        view["output"] = [_tool_output(attributes["output"])] if "output" in attributes else []
    else:
        view["input"] = [{"role": "user", "text": attributes["input"]}] if attributes.get("input") else []
        view["output"] = [{"role": "assistant", "text": attributes["output"]}] if attributes.get("output") else []

    return view


def _event_spans(span: Span, parent: dict[str, Any], start: datetime) -> list[dict[str, Any]]:
    """Approvals (request to decision), handoffs and guardrails, as child spans of the span they happened in."""
    drawn: list[dict[str, Any]] = []
    approvals: dict[str, dict[str, Any]] = {}

    for index, event in enumerate(span.events):
        data, at = event.attributes, _ms(event.time - start)
        base = {"parent": span.span_id, "agent": span.agent, "start_ms": at, "duration_ms": 0.0, "status": "ok", "error": None,
                "attributes": {}, "events": [], "cost_usd": None, "content_stored": parent["content_stored"]}

        if event.name == "approval.requested":
            view = {**base, "id": f"{span.span_id}:approval:{data.get('approval_id', index)}", "kind": "approval",
                    "name": f"approval: {data.get('tool_name', 'action')}", "status": "paused",
                    "input": [{"role": "data", "json": {key: data[key] for key in ("tool_name", "arguments", "reason", "expires_at") if key in data}}],
                    "output": [], "attributes": {"approval_id": data.get("approval_id"), "call_id": data.get("call_id")},
                    "events": [_event(event, start)]}
            approvals[str(data.get("approval_id"))] = view
            drawn.append(view)
        elif event.name == "approval.resolved":
            found = approvals.get(str(data.get("approval_id")))

            if found is not None:
                view = found
            else:  # the request was in an earlier part of a resumed run
                view = {**base, "id": f"{span.span_id}:approval:{data.get('approval_id', index)}", "kind": "approval",
                        "name": "approval", "input": [], "output": [], "attributes": {"approval_id": data.get("approval_id")}, "events": []}
                drawn.append(view)

            decision = data.get("decision")
            view["duration_ms"] = max(at - view["start_ms"], 0.0)
            view["status"] = "ok" if decision in ("approved", "modified") else "error"
            view["output"] = [{"role": "data", "json": {key: data[key] for key in ("decision", "decided_by", "reason") if key in data}}]
            view["attributes"].update({"decision": decision, "decided_by": data.get("decided_by")})
            view["events"].append(_event(event, start))
        elif event.name == "agent.handoff":
            drawn.append({**base, "id": f"{span.span_id}:handoff:{index}", "kind": "handoff",
                          "name": f"handoff to {data.get('to_agent', '?')}",
                          "input": [{"role": "data", "json": data.get("payload_preview")}] if data.get("payload_preview") is not None else [],
                          "output": [], "attributes": {key: data[key] for key in ("from_agent", "to_agent", "history", "call_id") if key in data},
                          "events": [_event(event, start)]})
        elif event.name == "guardrail.triggered":
            blocked = data.get("action") in ("block", "blocked", "raise", "reject")
            drawn.append({**base, "id": f"{span.span_id}:guardrail:{index}", "kind": "guardrail",
                          "name": f"{data.get('stage', 'guardrail')}: {data.get('guardrail', '?')}",
                          "status": "error" if blocked else "ok", "input": [],
                          "output": [{"role": "data", "json": data.get("detail")}] if data.get("detail") is not None else [],
                          "attributes": {key: data[key] for key in ("guardrail", "stage", "action") if key in data},
                          "events": [_event(event, start)]})

    return drawn


def _drawn_as_span(event: SpanEvent) -> bool:
    return event.name in ("approval.requested", "approval.resolved", "agent.handoff", "guardrail.triggered")


def _routing(span: Span, start: datetime) -> dict[str, Any] | None:
    """Why this model, and every attempt (retries and fallbacks) in order."""
    routed = next((event for event in span.events if event.name == "llm.routed"), None)
    attempts = [
        {"at_ms": _ms(event.time - start), "what": event.name.split(".")[1], **{k: v for k, v in event.attributes.items() if k != "request_id"}}
        for event in span.events
        if event.name in ("llm.retry.scheduled", "llm.fallback.triggered")
    ]

    if routed is None and not attempts:
        return None

    return {"routing": routed.attributes.get("routing") if routed else None, "chosen": routed.attributes.get("chosen") if routed else None,
            "attempts": attempts, "fallback_used": span.attributes.get("fallback_used"), "tries": span.attributes.get("attempts")}


def _event(event: SpanEvent, start: datetime) -> dict[str, Any]:
    return {"at_ms": _ms(event.time - start), "name": event.name, "level": _LEVEL.get(event.name, "info"),
            "text": _describe(event), "attributes": event.attributes}


def _describe(event: SpanEvent) -> str:
    data = event.attributes

    match event.name:
        case "llm.routed":
            routing = data.get("routing") or {}
            return f"Routed to {data.get('chosen')}. {routing.get('reason') or ''}".strip()
        case "llm.retry.scheduled":
            return f"Retry {data.get('attempt')} of {data.get('provider')}:{data.get('model')} in {data.get('delay_ms')} ms after {_error_text(data.get('error'))}."
        case "llm.fallback.triggered":
            return f"Fell back from {data.get('from_target')} to {data.get('to_target')} after {_error_text(data.get('error'))}."
        case "tool.failed":
            return f"{data.get('tool_name')} failed (attempt {data.get('attempt')}): {_error_text(data.get('error'))}" + (". Retrying." if data.get("will_retry") else ".")
        case "budget.warning" | "budget.exceeded":
            verb = "reached" if event.name == "budget.exceeded" else "is close to"
            return f"Spend {data.get('spent_usd')} USD {verb} the {data.get('scope')} limit of {data.get('limit_usd')} USD."
        case "approval.requested":
            return f"Paused: {data.get('tool_name')} needs a person's approval." + (f" {data['reason']}" if data.get("reason") else "")
        case "approval.resolved":
            return f"Decision: {data.get('decision')}" + (f" by {data['decided_by']}" if data.get("decided_by") else "") + "."
        case "agent.handoff":
            return f"Handed off from {data.get('from_agent')} to {data.get('to_agent')}."
        case "guardrail.triggered":
            return f"Guardrail {data.get('guardrail')} ({data.get('stage')}): {data.get('action')}."
        case "run.resumed":
            return f"Run resumed (replayed {data.get('replayed_steps', 0)} steps)."
        case _:
            return event.name


def _error_text(error: Any) -> str:
    if isinstance(error, dict):
        return str(error.get("code") or error.get("type") or "") + (f": {error['message']}" if error.get("message") else "")

    return str(error or "an error")


def _message(message: dict[str, Any]) -> dict[str, Any]:
    """A stored chat message as the UI shows it: text, or JSON, plus any tool calls."""
    role = str(message.get("role", "user"))
    content = message.get("content")
    shown: dict[str, Any] = {"role": role}

    if isinstance(content, str):
        shown["text"] = content
    elif isinstance(content, list):
        texts = [block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"]
        others = [block for block in content if not (isinstance(block, dict) and block.get("type") == "text")]
        shown["text"] = "\n\n".join(texts) if texts else None

        if others:
            shown["json"] = others

    if role == "tool" and isinstance(shown.get("text"), str):
        parsed = _maybe_json(shown["text"])

        if parsed is not None:
            shown.pop("text")
            shown["json"] = parsed

    calls = message.get("tool_calls")

    if isinstance(calls, list) and calls:
        shown["calls"] = [{"name": call.get("name"), "arguments": call.get("arguments")} for call in calls if isinstance(call, dict)]

    if message.get("is_error"):
        shown["error"] = True

    return shown


def _tool_output(output: Any) -> dict[str, Any]:
    parsed = _maybe_json(output) if isinstance(output, str) else output if isinstance(output, dict | list) else None
    return {"role": "tool", "json": parsed} if parsed is not None else {"role": "tool", "text": str(output)}


def _maybe_json(text: str) -> Any:
    stripped = text.strip()

    if not stripped or stripped[0] not in "[{":
        return None

    try:
        value = json.loads(stripped)
    except ValueError:
        return None

    return value if isinstance(value, dict | list) else None


def _score(score: Score) -> dict[str, Any]:
    return score.model_dump(mode="json")


def _short(text: str | None, limit: int) -> str | None:
    return text if text is None or len(text) <= limit else text[: limit - 1] + "…"


def _ms(delta: timedelta) -> float:
    return round(delta.total_seconds() * 1000, 1)


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None

    index = min(len(values) - 1, max(0, round(q * (len(values) - 1))))
    return values[index]
