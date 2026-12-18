"""Run events as short timeline lines for a UI (what the agents are doing, as it happens)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from orqestra.core.events import (
    ApprovalRequested,
    Event,
    LLMRequestCompleted,
    RunCompleted,
    RunPaused,
    RunResumed,
    StepCompleted,
    StepStarted,
    ToolCompleted,
    ToolFailed,
    ToolRequested,
)

AGENTS = {"editor": "🧭", "data_scout": "🛰️", "analyst": "🧮"}


@dataclass(frozen=True)
class Line:
    icon: str
    agent: str
    text: str
    detail: str | None = None
    kind: str = "info"  # info, tool, done, error, wait


def describe(event: Event) -> Line | None:
    """A line for the events worth showing; ``None`` for the rest."""
    agent = event.agent or "desk"

    if isinstance(event, StepStarted) and event.step_type == "agent":
        return Line(AGENTS.get(event.name or "", "🤖"), event.name or agent, "starts work", kind="info")

    if isinstance(event, StepCompleted) and event.step_type == "agent":
        return Line("↩️", event.name or agent, f"hands its answer back ({_seconds(event.duration_ms)})", kind="done")

    if isinstance(event, LLMRequestCompleted):
        tokens = event.usage.input_tokens + event.usage.output_tokens
        cost = f" · ${event.usage.cost_usd:.4f}" if event.usage.cost_usd is not None else " · cost unknown"
        return Line("💭", agent, f"model answered ({tokens:,} tokens{cost})", kind="info")

    if isinstance(event, ToolRequested) and event.tool_name not in AGENTS:
        return Line("⚙️", agent, f"calls {event.tool_name}", _short(event.arguments), kind="tool")

    if isinstance(event, ToolRequested):
        return Line(AGENTS[event.tool_name], agent, f"asks {event.tool_name}", _short(event.arguments.get("input")), kind="tool")

    if isinstance(event, ToolCompleted) and event.tool_name not in AGENTS:
        mark = "❌" if event.is_error else "✅"
        return Line(mark, agent, f"{event.tool_name} {'failed' if event.is_error else 'done'} ({_seconds(event.duration_ms)})", _short(event.result_preview), kind="error" if event.is_error else "done")

    if isinstance(event, ToolFailed) and not event.will_retry:
        return Line("❌", agent, f"{event.tool_name} failed", event.error.message, kind="error")

    if isinstance(event, ApprovalRequested):
        return Line("✋", agent, f"asks a person to approve {event.tool_name}", kind="wait")

    if isinstance(event, RunPaused):
        return Line("⏸️", agent, "paused: waiting for your decision (saved; safe to close the app)", kind="wait")

    if isinstance(event, RunResumed):
        return Line("▶️", agent, "resumed from where it stopped", kind="info")

    if isinstance(event, RunCompleted) and event.agent in (None, "editor"):
        return Line("🏁", agent, f"run completed ({_seconds(event.duration_ms)})", kind="done")

    return None


def _seconds(ms: float | None) -> str:
    return f"{ms / 1000:.1f}s" if ms is not None else "…"


def _short(value: Any, limit: int = 240) -> str | None:
    if value is None:
        return None

    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
