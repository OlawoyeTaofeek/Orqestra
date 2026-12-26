"""``orqestra traces``: read the local trace store in the terminal.

    orqestra traces                     # the newest traces
    orqestra traces show 3f2a           # one trace as a tree (an id prefix is enough)
    orqestra traces --db traces.db      # another store (default: telemetry.sqlite_path)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.tree import Tree

from orqestra.observability.exporters.sqlite import SQLiteTraceStore, TraceSummary
from orqestra.observability.spans import Span

if TYPE_CHECKING:
    from rich.console import RenderableType

__all__ = ["list_traces", "render_trace", "show_trace"]

_STATUS = {"ok": "green", "error": "red", "cancelled": "yellow", "unfinished": "yellow", "running": "yellow", "paused": "cyan"}
_ICON = {"agent": "▶", "llm": "◆", "tool": "⚙"}


def list_traces(store: SQLiteTraceStore, console: Console, *, limit: int = 20) -> None:
    traces = store.traces(limit)

    if not traces:
        console.print(f"No traces in {store.path}. Record some with oq.observability.trace(llm).")
        return

    table = Table(box=box.SIMPLE_HEAD, title=f"Traces in {store.path}", title_justify="left")

    for column in ("trace", "started", "agent", "status", "took", "model calls", "tool calls", "tokens", "cost", "input"):
        table.add_column(column, justify="right" if column in ("took", "model calls", "tool calls", "tokens", "cost") else "left", no_wrap=column != "input")

    for trace in traces:
        table.add_row(
            trace.trace_id[:8],
            trace.start_time.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
            escape(trace.name),
            f"[{_STATUS.get(trace.status, 'white')}]{trace.status}[/]",
            _took(trace.duration_ms),
            str(trace.model_calls),
            str(trace.tool_calls) + (f" [red]({trace.errors} err)[/]" if trace.errors else ""),
            f"{trace.input_tokens + trace.output_tokens:,}",
            _cost(trace),
            escape((trace.input or "").replace("\n", " ")[:60]),
        )

    console.print(table)


def show_trace(store: SQLiteTraceStore, console: Console, trace_id: str) -> None:
    summary = store.trace(trace_id)
    console.print(render_trace(store.spans(summary.trace_id), summary))


def render_trace(spans: list[Span], summary: TraceSummary | None = None) -> RenderableType:
    """A rich tree of ``spans`` (parents before children, as ``SQLiteTraceStore.spans`` returns them)."""
    title = "trace"

    if summary is not None:
        title = (
            f"[bold]trace {summary.trace_id[:8]}[/] · {escape(summary.name)} · "
            f"[{_STATUS.get(summary.status, 'white')}]{summary.status}[/] · {_took(summary.duration_ms)} · {_cost(summary)}"
        )

    root = Tree(title)
    nodes: dict[str, Tree] = {}

    for span in spans:
        parent = nodes.get(span.parent_span_id or "", root)
        node = parent.add(_label(span))
        nodes[span.span_id] = node

        for line in _details(span):
            node.add(line)

    return root


def _label(span: Span) -> str:
    a = span.attributes
    colour = _STATUS.get(span.status, "white")
    parts = [f"[{colour}]{_ICON.get(span.kind, '•')}[/] [bold]{escape(span.name)}[/]", f"[dim]{_took(span.duration_ms)}[/]"]

    if span.kind == "llm":
        parts.append(f"[dim]{a.get('input_tokens', 0):,} in / {a.get('output_tokens', 0):,} out[/]")
        parts.append("[yellow]cost unknown[/]" if a.get("cost_usd") is None else f"[dim]${a['cost_usd']:.5f}[/]")

    if span.status != "ok":
        parts.append(f"[{colour}]{span.status}[/]")

    return " · ".join(parts)


def _details(span: Span) -> list[str]:
    a = span.attributes
    lines: list[str] = []

    if span.kind == "agent" and a.get("input"):
        lines.append(f"[dim]input:[/] {escape(_short(a['input']))}")

    if span.kind == "tool" and a.get("arguments"):
        lines.append(f"[cyan]args:[/] {escape(_short(str(a['arguments'])))}")

    if a.get("output"):
        lines.append(f"[dim]output:[/] {escape(_short(str(a['output'])))}")

    if span.error and span.status != "ok":
        lines.append(f"[red]error:[/] {escape(_short(span.error))}")

    for event in span.events:
        lines.append(f"[yellow]• {escape(event.name)}[/] [dim]{escape(_short(str(event.attributes)))}[/]")

    return lines


def _short(text: str, limit: int = 160) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _took(ms: float | None) -> str:
    if ms is None:
        return "-"

    return f"{ms:,.0f} ms" if ms < 1000 else f"{ms / 1000:.1f}s"


def _cost(trace: TraceSummary) -> str:
    known = f"${trace.cost_usd:.5f}" if trace.cost_usd is not None else "$0"

    return f"{known} + {trace.unpriced_calls} unpriced" if trace.unpriced_calls else known
