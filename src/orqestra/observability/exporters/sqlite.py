"""The local trace store: every span in one SQLite file. Free, offline, no account.

    >>> store = SQLiteTraceStore("traces.db")
    >>> with oq.observability.trace(llm, store):
    ...     agent.run("...")
    >>> store.traces()[0]                 # newest first: name, status, time, model and tool calls, tokens, cost
    >>> store.spans(trace_id)              # the tree, parents before children
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from orqestra.observability.spans import Span

__all__ = ["SQLiteTraceStore", "TraceSummary"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS spans (
    trace_id TEXT NOT NULL,
    span_id TEXT NOT NULL,
    parent_span_id TEXT,
    run_id TEXT,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    agent TEXT,
    start_time TEXT NOT NULL,
    end_time TEXT,
    status TEXT NOT NULL,
    error TEXT,
    cost_usd REAL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    attributes TEXT NOT NULL,
    events TEXT NOT NULL,
    PRIMARY KEY (trace_id, span_id)
);
CREATE INDEX IF NOT EXISTS spans_by_time ON spans (start_time);
"""


class TraceSummary(BaseModel):
    """One trace at a glance. ``cost_usd`` is ``None`` when no model call had a price; ``unpriced_calls`` says how
    many had none (their cost is unknown, not zero)."""

    trace_id: str
    run_id: str | None = None
    name: str
    agent: str | None
    status: str
    start_time: datetime
    end_time: datetime | None
    model_calls: int
    tool_calls: int
    errors: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    unpriced_calls: int
    input: str | None = None
    output: str | None = None

    @property
    def duration_ms(self) -> float | None:
        return None if self.end_time is None else (self.end_time - self.start_time).total_seconds() * 1000


class SQLiteTraceStore:
    """Writes spans to ``path`` (a ``SpanExporter``) and reads traces back.

    A span written twice (exported again, or exported unfinished and then finished) keeps its latest version.
    """

    def __init__(self, path: str | Path = "orqestra-traces.db") -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

        with self._connect() as db:
            db.executescript(_SCHEMA)

    # ---------------------------------------------------------------- writing

    def export_spans(self, spans: Sequence[Span]) -> None:
        rows = [
            (
                span.trace_id, span.span_id, span.parent_span_id, span.run_id, span.kind, span.name, span.agent,
                span.start_time.isoformat(), span.end_time.isoformat() if span.end_time else None, span.status, span.error,
                span.cost_usd, _int(span.attributes.get("input_tokens")), _int(span.attributes.get("output_tokens")),
                json.dumps(span.attributes, ensure_ascii=False, default=str),
                json.dumps([event.model_dump(mode="json") for event in span.events], ensure_ascii=False),
            )
            for span in spans
        ]

        with self._connect() as db:
            db.executemany("INSERT OR REPLACE INTO spans VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def shutdown(self) -> None:
        pass

    # ---------------------------------------------------------------- reading

    def traces(self, limit: int = 20, *, offset: int = 0, run_id: str | None = None) -> list[TraceSummary]:
        """The newest traces first; ``run_id``: only that run's (a paused run that was resumed has one per part)."""
        where = "WHERE trace_id IN (SELECT trace_id FROM spans WHERE run_id = ?)" if run_id is not None else ""
        query = f"""
            SELECT trace_id, MIN(start_time), MAX(end_time),
                   SUM(kind = 'llm'), SUM(kind = 'tool'), SUM(status = 'error'),
                   COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0),
                   SUM(cost_usd), SUM(kind = 'llm' AND cost_usd IS NULL)
            FROM spans {where} GROUP BY trace_id ORDER BY MIN(start_time) DESC LIMIT ? OFFSET ?
        """
        values: tuple[Any, ...] = (run_id, limit, offset) if run_id is not None else (limit, offset)

        with self._connect() as db:
            rows = db.execute(query, values).fetchall()
            return [self._summary(db, row) for row in rows]

    def spans(self, trace_id: str) -> list[Span]:
        """Every span of a trace, parents before children (then by start time). ``trace_id`` may be a prefix."""
        full = self.resolve(trace_id)

        with self._connect() as db:
            rows = db.execute("SELECT * FROM spans WHERE trace_id = ? ORDER BY start_time", (full,)).fetchall()

        spans = [_span(row) for row in rows]

        return _tree_order(spans)

    def trace(self, trace_id: str) -> TraceSummary:
        full = self.resolve(trace_id)

        for summary in self.traces(limit=1_000_000):
            if summary.trace_id == full:
                return summary

        raise KeyError(trace_id)  # pragma: no cover - resolve already found it

    def resolve(self, prefix: str) -> str:
        """The full trace id that starts with ``prefix``. Raises ``KeyError`` if none or several match."""
        with self._connect() as db:
            found = [row[0] for row in db.execute("SELECT DISTINCT trace_id FROM spans WHERE trace_id LIKE ? LIMIT 2", (prefix + "%",))]

        if len(found) != 1:
            raise KeyError(f"No trace starts with {prefix!r}." if not found else f"Several traces start with {prefix!r}; give more of the id.")

        return str(found[0])

    def delete(self, trace_id: str) -> int:
        """Delete a trace; returns how many spans went."""
        with self._connect() as db:
            return db.execute("DELETE FROM spans WHERE trace_id = ?", (self.resolve(trace_id),)).rowcount

    # ---------------------------------------------------------------- helpers

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            db = sqlite3.connect(self.path, timeout=10)
            db.row_factory = sqlite3.Row

            try:
                db.execute("PRAGMA journal_mode=WAL")
                yield db
                db.commit()
            finally:
                db.close()

    def _summary(self, db: sqlite3.Connection, row: Any) -> TraceSummary:
        trace_id = row[0]
        root = db.execute(
            "SELECT name, agent, status, attributes, run_id FROM spans WHERE trace_id = ? AND parent_span_id IS NULL ORDER BY start_time LIMIT 1",
            (trace_id,),
        ).fetchone()
        attributes = json.loads(root["attributes"]) if root is not None else {}
        priced = row[8]

        return TraceSummary(
            trace_id=trace_id,
            run_id=root["run_id"] if root is not None else None,
            name=root["name"] if root is not None else "(no root span)",
            agent=root["agent"] if root is not None else None,
            status=root["status"] if root is not None else "unfinished",
            start_time=datetime.fromisoformat(row[1]),
            end_time=datetime.fromisoformat(row[2]) if row[2] else None,
            model_calls=row[3] or 0,
            tool_calls=row[4] or 0,
            errors=row[5] or 0,
            input_tokens=row[6],
            output_tokens=row[7],
            cost_usd=float(priced) if priced is not None else None,
            unpriced_calls=row[9] or 0,
            input=attributes.get("input"),
            output=attributes.get("output"),
        )


def _int(value: Any) -> int | None:
    return int(value) if isinstance(value, int | float) else None


def _span(row: sqlite3.Row) -> Span:
    return Span(
        trace_id=row["trace_id"], span_id=row["span_id"], parent_span_id=row["parent_span_id"], run_id=row["run_id"],
        kind=row["kind"], name=row["name"], agent=row["agent"], start_time=datetime.fromisoformat(row["start_time"]),
        end_time=datetime.fromisoformat(row["end_time"]) if row["end_time"] else None, status=row["status"],
        error=row["error"], attributes=json.loads(row["attributes"]), events=json.loads(row["events"]),
    )


def _tree_order(spans: list[Span]) -> list[Span]:
    """Depth-first: each span followed by its children, siblings by start time."""
    ids = {span.span_id for span in spans}
    children: dict[str | None, list[Span]] = {}

    for span in spans:
        parent = span.parent_span_id if span.parent_span_id in ids else None
        children.setdefault(parent, []).append(span)

    ordered: list[Span] = []

    def walk(parent: str | None) -> None:
        for span in sorted(children.get(parent, []), key=lambda s: s.start_time):
            ordered.append(span)
            walk(span.span_id)

    walk(None)

    return ordered
