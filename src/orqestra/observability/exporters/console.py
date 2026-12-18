"""A live terminal view of a run, drawn with ``rich``.

It shows, as it happens: which agent is working, each model call and the text it streams back, every tool call
with its arguments and its output, when one agent hands work to another and what comes back, retries,
fallbacks, approvals, guardrails and budget warnings, and a cost and token summary at the end.

It is an ``Exporter`` (see ``base.py``): it reads the same events a trace exporter will, so nothing here is
specific to the terminal except the drawing.

Example:
    >>> from orqestra.observability import ConsoleView
    >>> with ConsoleView(llm):
    ...     result = agent.run("...")
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from orqestra.core.errors import ConfigurationError
from orqestra.core.events import (
    ApprovalRequested,
    ApprovalResolved,
    BudgetExceeded,
    BudgetWarning,
    ErrorInfo,
    Event,
    GuardrailTriggered,
    HandoffOccurred,
    LLMFallbackTriggered,
    LLMRequestCompleted,
    LLMRequestFailed,
    LLMRequestStarted,
    LLMRetryScheduled,
    LLMTextDelta,
    RunCancelled,
    RunCompleted,
    RunFailed,
    RunPaused,
    RunResumed,
    RunStarted,
    Subscription,
    ToolCompleted,
    ToolFailed,
    ToolRequested,
)
from orqestra.observability.exporters.base import watch

if TYPE_CHECKING:
    from rich.console import Console
    from rich.text import Text

__all__ = ["ConsoleView"]

_COLOURS = ("cyan", "magenta", "green", "yellow", "blue", "bright_red", "bright_cyan", "bright_magenta")


@dataclass
class _Agent:
    name: str
    depth: int
    colour: str
    model_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    unpriced_calls: int = 0
    hosted_calls: int = 0


@dataclass
class _Call:
    agent: str
    tool_name: str
    child: str | None = None


@dataclass
class _Totals:
    agents: dict[str, _Agent] = field(default_factory=dict)
    calls: dict[str, _Call] = field(default_factory=dict)


class ConsoleView:
    """Draws a run in the terminal as it happens.

    Args:
        target: An ``LLM``, ``RunContext`` or ``EventBus`` to watch now; or ``None`` and ``attach`` later.
        console: A ``rich.console.Console`` to draw on (default: a new one on standard output).
        text: Show the models' replies as they stream. Agents stream their model calls while this is on.
        reasoning: Also show readable reasoning, when the model streams it.
        arguments: Show each tool call's arguments.
        outputs: Show each tool call's output (the event's preview, at most 500 characters).
        max_lines: The most lines of one tool output or argument block to show.

    Nothing secret is added here: it shows the same previews the events carry, which are clipped where they are
    made. Tool output is shown as data; it is never interpreted.
    """

    wants_text: bool

    def __init__(
        self,
        target: Any = None,
        *,
        console: Console | None = None,
        text: bool = True,
        reasoning: bool = False,
        arguments: bool = True,
        outputs: bool = True,
        max_lines: int = 8,
    ) -> None:
        try:
            from rich.console import Console as RichConsole
        except ImportError as exc:  # pragma: no cover - rich is installed with the SDK today
            raise ConfigurationError("ConsoleView draws with rich, which is not installed. Run: pip install rich") from exc

        if max_lines < 1:
            raise ValueError("max_lines must be at least 1.")

        self.console: Console = console if console is not None else RichConsole(highlight=False)
        self.wants_text = text
        self.reasoning = reasoning
        self.arguments = arguments
        self.outputs = outputs
        self.max_lines = max_lines
        self._lock = threading.RLock()
        self._subscriptions: list[Subscription] = []
        self._totals = _Totals()
        self._streaming: tuple[str, bool] | None = None  # (request id, reasoning) of the text being drawn
        self._streamed: set[str] = set()
        self._requests: dict[str, str] = {}  # request id -> agent

        if target is not None:
            self.attach(target)

    # ------------------------------------------------------------ lifecycle

    def attach(self, target: Any) -> Self:
        """Start showing the events of ``target`` (an ``LLM``, ``RunContext`` or ``EventBus``)."""
        self._subscriptions.append(watch(target, self))
        return self

    def close(self) -> None:
        """Stop showing events (safe to call twice)."""
        for subscription in self._subscriptions:
            subscription.unsubscribe()

        self._subscriptions.clear()
        self.shutdown()

    def shutdown(self) -> None:
        """Finish any open line, and summarise activity no run-ended event covered (a run on a context you made)."""
        with self._lock:
            self._end_text()

            if any(agent.model_calls or agent.tool_calls for agent in self._totals.agents.values()):
                self._summarise("view closed", "yellow", None)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    # --------------------------------------------------------------- events

    def export(self, event: Event) -> None:
        with self._lock:
            try:
                self._draw(event)
            except Exception as exc:  # noqa: BLE001 - a drawing bug must never break the run being watched
                self.console.print(f"[dim red](console view could not draw {event.type}: {exc})[/]")

    def _draw(self, event: Event) -> None:
        if isinstance(event, LLMTextDelta):
            self._text(event)
            return

        self._end_text()

        if isinstance(event, RunStarted):
            self._run_started(event)
        elif isinstance(event, LLMRequestStarted):
            self._model_started(event)
        elif isinstance(event, LLMRequestCompleted):
            self._model_completed(event)
        elif isinstance(event, LLMRequestFailed):
            self._line(event.agent, f"[red]✗ model call failed[/] after {event.attempts} attempt(s): {_error(event.error)}")
        elif isinstance(event, LLMRetryScheduled):
            self._line(
                event.agent,
                f"[yellow]↻ retrying {event.provider}:{event.model}[/] in {event.delay_ms / 1000:.1f}s "
                f"(attempt {event.attempt} failed: {_error(event.error)})",
            )
        elif isinstance(event, LLMFallbackTriggered):
            self._line(event.agent, f"[yellow]⇄ falling back[/] {event.from_target} → {event.to_target}: {_error(event.error)}")
        elif isinstance(event, ToolRequested):
            self._tool_requested(event)
        elif isinstance(event, ToolCompleted):
            self._tool_completed(event)
        elif isinstance(event, ToolFailed):
            retry = " - retrying" if event.will_retry else ""
            self._line(event.agent, f"[red]✗ {event.tool_name} failed[/] (attempt {event.attempt}){retry}: {_error(event.error)}")
        elif isinstance(event, HandoffOccurred):
            self._handoff(event)
        elif isinstance(event, ApprovalRequested):
            self._line(event.agent, f"[bold yellow]? approval needed[/] for {event.tool_name or 'an action'}: {event.reason or ''}")
        elif isinstance(event, ApprovalResolved):
            self._line(event.agent, f"[yellow]approval {event.decision}[/]" + (f" by {event.decided_by}" if event.decided_by else ""))
        elif isinstance(event, GuardrailTriggered):
            self._line(event.agent, f"[bold yellow]⛨ guardrail {event.guardrail}[/] ({event.stage}): {event.action} {event.detail or ''}")
        elif isinstance(event, BudgetWarning):
            self._line(event.agent, f"[yellow]$ budget {event.scope}: ${event.spent_usd:.4f} of ${event.limit_usd:.4f} spent[/]")
        elif isinstance(event, BudgetExceeded):
            self._line(event.agent, f"[bold red]$ budget {event.scope} exceeded: ${event.spent_usd:.4f} of ${event.limit_usd:.4f}[/]")
        elif isinstance(event, RunCompleted):
            self._run_ended(event, "completed", event.duration_ms, event.output_preview)
        elif isinstance(event, RunFailed):
            self._run_ended(event, "failed", event.duration_ms, _error(event.error))
        elif isinstance(event, RunCancelled):
            self._run_ended(event, "cancelled", None, None)
        elif isinstance(event, RunPaused):
            self._run_ended(event, "paused: waiting for approval", None, "Saved. Continue it with agent.resume(run_id, approvals={...}).")
        elif isinstance(event, RunResumed):
            self._line(event.agent, f"[bold cyan]↻ resumed[/] from step {event.from_step}")

    # --------------------------------------------------------------- agents

    def _agent(self, name: str | None) -> _Agent:
        """The agent ``name``. An agent seen for the first time while a tool call is open was called by it."""
        key = name or "run"
        found = self._totals.agents.get(key)

        if found is not None:
            return found

        caller = self._caller_of(key)
        depth = self._totals.agents[caller.agent].depth + 1 if caller is not None else 0
        agent = _Agent(key, depth, _COLOURS[len(self._totals.agents) % len(_COLOURS)])
        self._totals.agents[key] = agent

        if caller is not None:
            caller.child = key
            parent = self._totals.agents[caller.agent]
            self._print(
                parent.depth + 1,
                self._label(agent) + f" [dim]starts, asked by[/] {self._name(parent)}",
            )

        return agent

    def _caller_of(self, name: str) -> _Call | None:
        """The open tool call that started agent ``name``: one named after it, else the latest one without a child."""
        open_calls = [call for call in self._totals.calls.values() if call.agent != name and call.child is None]

        for call in reversed(open_calls):
            if call.tool_name == name:
                return call

        return open_calls[-1] if open_calls else None

    # ---------------------------------------------------------------- parts

    def _run_started(self, event: RunStarted) -> None:
        from rich.panel import Panel
        from rich.text import Text

        agent = self._agent(event.agent or event.name)
        body = Text(_clip(event.input_preview or "", 6), style="white")
        title = f"[bold {agent.colour}]{agent.name}[/] [dim]· {event.kind} run · {event.model or ''}[/]"
        self.console.print(Panel(body, title=title, title_align="left", border_style=agent.colour))

    def _model_started(self, event: LLMRequestStarted) -> None:
        agent = self._agent(event.agent)
        agent.model_calls += 1
        self._requests[event.request_id] = agent.name
        tools = f" · {event.tool_count} tools" if event.tool_count else ""
        self._line(
            event.agent,
            f"[bold]◆ model call {agent.model_calls}[/] [dim]{event.provider}:{event.model} · "
            f"{event.message_count} messages{tools}[/]",
        )

    def _text(self, event: LLMTextDelta) -> None:
        if event.reasoning and not self.reasoning:
            return

        agent = self._agent(self._requests.get(event.request_id, event.agent))
        key = (event.request_id, event.reasoning)
        style = "dim italic" if event.reasoning else "white"

        if self._streaming != key:
            self._end_text()
            label = "thinks" if event.reasoning else "says"
            self.console.print(self._indent(agent.depth + 1) + _markup(f"[{agent.colour}]{_escape(agent.name)} » {label}:[/] "), end="")
            self._streaming = key
            self._streamed.add(event.request_id)

        pieces = event.text.split("\n")

        for index, piece in enumerate(pieces):
            if index:
                self.console.print()
                self.console.print(self._indent(agent.depth + 1) + "  ", end="")

            if piece:
                self.console.print(piece, style=style, end="", markup=False, highlight=False, soft_wrap=True)

    def _end_text(self) -> None:
        if self._streaming is not None:
            self._streaming = None
            self.console.print()

    def _model_completed(self, event: LLMRequestCompleted) -> None:
        agent = self._agent(self._requests.pop(event.request_id, event.agent))
        usage = event.usage
        parts = [f"{(event.latency_ms or 0) / 1000:.1f}s"]

        if usage is not None:
            agent.input_tokens += usage.input_tokens
            agent.output_tokens += usage.output_tokens
            parts.append(f"{usage.input_tokens:,} in / {usage.output_tokens:,} out tokens")
            for tool, count in _hosted_calls(usage.provider_data.get("hosted_tool_calls")).items():
                agent.hosted_calls += count
                parts.append(f"{count} hosted {tool} call{'s' if count != 1 else ''} (run by {event.provider})")

            if usage.cost_usd is None:
                agent.unpriced_calls += 1
                parts.append("cost unknown")
            else:
                agent.cost_usd += usage.cost_usd
                parts.append(f"${usage.cost_usd:.5f}")

        if event.attempts > 1:
            parts.append(f"{event.attempts} attempts")

        if event.fallback_used:
            parts.append("fallback model")

        then = {"tool_calls": "→ calls tools", "stop": "→ answers", "length": "→ cut off at the token limit"}
        parts.append(then.get(str(event.finish_reason), f"→ {event.finish_reason}"))

        if event.request_id not in self._streamed and event.response_preview and self.wants_text:
            self._print(agent.depth + 1, f"[{agent.colour}]{_escape(agent.name)} » says:[/] " + _escape(_clip(event.response_preview, self.max_lines)))

        self._streamed.discard(event.request_id)
        self._line(agent.name, "[dim]✓ " + " · ".join(parts) + "[/]")

    def _tool_requested(self, event: ToolRequested) -> None:
        agent = self._agent(event.agent)
        agent.tool_calls += 1
        self._totals.calls[event.call_id] = _Call(agent.name, event.tool_name)
        invalid = "" if event.arguments_valid else " [red](arguments did not match the schema)[/]"
        compact = _compact(event.arguments) if self.arguments and event.arguments else None
        inline = f" [cyan]{_escape(compact)}[/]" if compact is not None and len(compact) <= 90 else ""
        self._line(agent.name, f"[bold]⚙ {_escape(event.tool_name)}[/]{inline}{invalid}")

        if self.arguments and event.arguments and not inline:
            self._block(agent.depth + 2, _pretty(event.arguments), "dim cyan")

    def _tool_completed(self, event: ToolCompleted) -> None:
        call = self._totals.calls.pop(event.call_id, None)
        agent = self._agent(call.agent if call is not None else event.agent)
        took = f" {event.duration_ms:,.0f} ms" if event.duration_ms is not None else ""
        cached = " (cached)" if event.cached else ""
        size = len(event.result_preview or "")

        if event.is_error:
            agent.tool_errors += 1
            self._line(agent.name, f"[red]✗ {_escape(event.tool_name)} returned an error[/][dim]{took}[/] - the model sees it and can retry")
        elif call is not None and call.child is not None:
            child = self._totals.agents[call.child]
            self._line(
                agent.name,
                f"[green]↩[/] {self._name(child)} [dim]hands its answer back to[/] {self._name(agent)}"
                f"[dim]{took}{cached} · {size:,}{'+' if size >= 500 else ''} chars[/]",
            )
        else:
            self._line(agent.name, f"[green]✓ {_escape(event.tool_name)}[/][dim]{took}{cached} → back to the model[/]")

        if self.outputs and event.result_preview:
            self._block(agent.depth + 2, event.result_preview, "red" if event.is_error else "grey70")

    def _handoff(self, event: HandoffOccurred) -> None:
        source = self._agent(event.from_agent)
        self._line(source.name, f"[bold magenta]⇢ hands the conversation to {_escape(event.to_agent)}[/]")
        target = self._totals.agents.get(event.to_agent)

        if target is None:
            self._totals.agents[event.to_agent] = _Agent(
                event.to_agent, source.depth, _COLOURS[len(self._totals.agents) % len(_COLOURS)]
            )

        if event.payload_preview:
            self._block(source.depth + 2, event.payload_preview, "dim")

    def _run_ended(self, event: Event, how: str, duration_ms: float | None, detail: str | None) -> None:

        colour = {"completed": "green", "failed": "red"}.get(how, "yellow")
        self._summarise(f"run {how}", colour, duration_ms)

        if detail and how != "completed":  # a failure's error, or what to do next
            self.console.print(f"[{colour}]{_escape(detail)}[/]")

    def _summarise(self, heading: str, colour: str, duration_ms: float | None) -> None:
        """Tokens, tool calls and cost per agent since the last summary; then start counting afresh."""
        from rich import box
        from rich.table import Table

        agents = list(self._totals.agents.values())
        table = Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False)

        for column in ("agent", "model calls", "tool calls", "tokens in", "tokens out", "cost"):
            table.add_column(column, justify="left" if column == "agent" else "right")

        for agent in agents:
            table.add_row(
                f"{'  ' * agent.depth}[{agent.colour}]{agent.name}[/]",
                str(agent.model_calls),
                f"{agent.tool_calls}" + (f" [red]({agent.tool_errors} errors)[/]" if agent.tool_errors else ""),
                f"{agent.input_tokens:,}",
                f"{agent.output_tokens:,}",
                _cost(agent.cost_usd, agent.unpriced_calls),
            )

        cost = sum(agent.cost_usd for agent in agents)
        unpriced = sum(agent.unpriced_calls for agent in agents)
        took = f" in {duration_ms / 1000:.1f}s" if duration_ms is not None else ""
        self.console.rule(f"[bold {colour}]{heading}{took}[/] · {_cost(cost, unpriced)}", style=colour)
        self.console.print(table)
        self._totals = _Totals()
        self._requests.clear()
        self._streamed.clear()

    # -------------------------------------------------------------- drawing

    def _name(self, agent: _Agent) -> str:
        return f"[bold {agent.colour}]{_escape(agent.name)}[/]"

    def _label(self, agent: _Agent) -> str:
        return f"[bold {agent.colour}]▶ {_escape(agent.name)}[/]"

    def _indent(self, depth: int) -> Text:
        from rich.text import Text

        line = Text()

        for level in range(depth):
            colour = next((a.colour for a in self._totals.agents.values() if a.depth == level), "grey50")
            line.append("│ ", style=colour)

        return line

    def _line(self, agent_name: str | None, markup: str) -> None:
        agent = self._agent(agent_name)
        self._print(agent.depth + 1, f"[{agent.colour}]{_escape(agent.name)}[/] {markup}")

    def _print(self, depth: int, markup: str) -> None:
        from rich.text import Text

        self.console.print(self._indent(depth) + Text.from_markup(markup), soft_wrap=False)

    def _block(self, depth: int, text: str, style: str) -> None:
        from rich.text import Text

        for line in _clip(text, self.max_lines).splitlines() or [""]:
            self.console.print(self._indent(depth) + Text(line, style=style), overflow="ellipsis", no_wrap=True)


def _markup(markup: str) -> Text:
    from rich.text import Text

    return Text.from_markup(markup)


def _hosted_calls(value: Any) -> dict[str, int]:
    """``{tool: calls}`` from usage ``provider_data["hosted_tool_calls"]`` (a mapping; a bare count is accepted)."""
    if isinstance(value, dict):
        return {str(tool): int(count) for tool, count in value.items() if isinstance(count, int | float) and count > 0}

    if isinstance(value, int | float) and value > 0:
        return {"tool": int(value)}

    return {}


def _clip(text: str, max_lines: int) -> str:
    lines = text.strip().splitlines()

    if len(lines) <= max_lines:
        return "\n".join(lines)

    return "\n".join([*lines[:max_lines], f"… {len(lines) - max_lines} more lines"])


def _pretty(arguments: Any) -> str:
    try:
        return json.dumps(arguments, indent=2, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(arguments)


def _compact(arguments: Any) -> str:
    try:
        return json.dumps(arguments, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(arguments)


def _escape(text: str) -> str:
    from rich.markup import escape

    return escape(text)


def _error(error: ErrorInfo) -> str:
    status = f" (HTTP {error.status_code})" if error.status_code else ""
    return _escape(f"{error.code}{status}: {error.message[:300]}")


def _cost(cost: float, unpriced: int) -> str:
    if unpriced:
        return f"${cost:.5f} + {unpriced} unpriced call(s)"

    return f"${cost:.5f}"
