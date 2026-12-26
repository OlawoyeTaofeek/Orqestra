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
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from orqestra.observability.spans import Span

__all__ = ["ProjectSummary", "SQLiteTraceStore", "Score", "TraceSummary"]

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
CREATE TABLE IF NOT EXISTS projects (
    name TEXT PRIMARY KEY,
    description TEXT,
    environment TEXT,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scores (
    score_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    span_id TEXT,
    name TEXT NOT NULL,
    value TEXT NOT NULL,
    data_type TEXT NOT NULL,
    source TEXT NOT NULL,
    comment TEXT,
    created_by TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS scores_by_trace ON scores (trace_id);
"""

_ADDED_COLUMNS = {"project": "TEXT", "environment": "TEXT", "session_id": "TEXT"}  # added after the first version
_COLUMNS = (
    "trace_id", "span_id", "parent_span_id", "run_id", "kind", "name", "agent", "start_time", "end_time", "status",
    "error", "cost_usd", "input_tokens", "output_tokens", "attributes", "events", "project", "environment", "session_id",
)


class Score(BaseModel):
    """A judgement on a trace or one span: a person's thumbs up, a rule's pass, a judge model's number."""

    score_id: str
    trace_id: str
    span_id: str | None = None
    name: str
    value: float | bool | str
    data_type: str
    source: str = "api"
    comment: str | None = None
    created_by: str | None = None
    created_at: datetime


class ProjectSummary(BaseModel):
    """One project: what the tracer called it, and its traces at a glance."""

    name: str
    description: str | None = None
    environment: str | None = None
    traces: int
    errors: int
    cost_usd: float | None
    first_seen: datetime
    last_seen: datetime


class TraceSummary(BaseModel):
    """One trace at a glance. ``cost_usd`` is ``None`` when no model call had a price; ``unpriced_calls`` says how
    answered calls had none (their cost is unknown, not zero; a call that failed costs nothing)."""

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
    project: str | None = None
    environment: str | None = None
    session_id: str | None = None
    tags: list[str] = []
    models: list[str] = []
    span_count: int = 0

    @property
    def duration_ms(self) -> float | None:
        return None if self.end_time is None else (self.end_time - self.start_time).total_seconds() * 1000


class SQLiteTraceStore:
    """Writes spans to ``path`` (a ``SpanExporter``) and reads traces back.

    A span written twice (exported again, or exported unfinished and then finished) keeps its latest version.
    So a tracer also writes each span when it opens (status ``running``): a trace shows while its run is going.
    """

    #: Takes a span again when it changes, so it also receives spans that are still running.
    accepts_updates = True

    def __init__(self, path: str | Path = "orqestra-traces.db") -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

        with self._connect() as db:
            db.executescript(_SCHEMA)
            present = {row[1] for row in db.execute("PRAGMA table_info(spans)")}

            for column, kind in _ADDED_COLUMNS.items():  # a file from an earlier version: add what is missing
                if column not in present:
                    db.execute(f"ALTER TABLE spans ADD COLUMN {column} {kind}")

            db.execute("CREATE INDEX IF NOT EXISTS spans_by_project ON spans (project, start_time)")

    # ---------------------------------------------------------------- writing

    def export_spans(self, spans: Sequence[Span]) -> None:
        rows = [
            (
                span.trace_id, span.span_id, span.parent_span_id, span.run_id, span.kind, span.name, span.agent,
                span.start_time.isoformat(), span.end_time.isoformat() if span.end_time else None, span.status, span.error,
                span.cost_usd, _int(span.attributes.get("input_tokens")), _int(span.attributes.get("output_tokens")),
                json.dumps(span.attributes, ensure_ascii=False, default=str),
                json.dumps([event.model_dump(mode="json") for event in span.events], ensure_ascii=False),
                _text(span.attributes.get("project")), _text(span.attributes.get("environment")),
                _text(span.attributes.get("session_id")),
            )
            for span in spans
        ]
        projects = {
            name: (span.attributes.get("project_description"), span.attributes.get("environment"), span.start_time.isoformat())
            for span in spans
            if (name := _text(span.attributes.get("project"))) is not None
        }
        insert = f"INSERT OR REPLACE INTO spans ({', '.join(_COLUMNS)}) VALUES ({', '.join('?' for _ in _COLUMNS)})"

        with self._connect() as db:
            db.executemany(insert, rows)

            for name, (description, environment, seen) in projects.items():
                db.execute(
                    """INSERT INTO projects (name, description, environment, first_seen, last_seen) VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT(name) DO UPDATE SET description = COALESCE(excluded.description, description),
                       environment = COALESCE(excluded.environment, environment),
                       last_seen = MAX(last_seen, excluded.last_seen), first_seen = MIN(first_seen, excluded.first_seen)""",
                    (name, _text(description), _text(environment), seen, seen),
                )

    def shutdown(self) -> None:
        pass

    # ---------------------------------------------------------------- reading

    def traces(
        self,
        limit: int = 20,
        *,
        offset: int = 0,
        run_id: str | None = None,
        project: str | None = None,
        session_id: str | None = None,
        status: str | None = None,
        search: str | None = None,
    ) -> list[TraceSummary]:
        """The newest traces first. Filters: ``run_id`` (a paused run that was resumed has one trace per part),
        ``project`` (``"default"`` means traces with none), ``session_id``, ``status`` (of the top span) and
        ``search`` (text in any span's name or stored attributes)."""
        filters: list[tuple[str, str]] = []

        if status is not None:
            filters.append(("parent_span_id IS NULL AND status = ?", status))
        if search:
            escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            filters.append(("(name LIKE ? ESCAPE '\\' OR attributes LIKE ? ESCAPE '\\')", f"%{escaped}%"))

        if run_id is not None:
            filters.append(("run_id = ?", run_id))
        if project is not None:
            filters.append(("COALESCE(project, 'default') = ?", project))
        if session_id is not None:
            filters.append(("session_id = ?", session_id))

        where = " AND ".join(f"trace_id IN (SELECT trace_id FROM spans WHERE {test})" for test, _ in filters)
        values_in = [value for test, value in filters for _ in range(test.count("?"))]
        query = f"""
            SELECT trace_id, MIN(start_time), MAX(end_time),
                   SUM(kind = 'llm'), SUM(kind = 'tool'), SUM(status = 'error'),
                   COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0),
                   SUM(cost_usd), SUM(kind = 'llm' AND cost_usd IS NULL AND status = 'ok'), COUNT(*)
            FROM spans {"WHERE " + where if where else ""} GROUP BY trace_id ORDER BY MIN(start_time) DESC LIMIT ? OFFSET ?
        """
        values: tuple[Any, ...] = (*values_in, limit, offset)

        with self._connect() as db:
            rows = db.execute(query, values).fetchall()
            return [self._summary(db, row) for row in rows]

    def summary(self, trace_id: str) -> TraceSummary:
        """One trace at a glance (``trace_id`` may be a prefix). Raises ``KeyError`` for an unknown trace."""
        full = self.resolve(trace_id)
        query = """
            SELECT trace_id, MIN(start_time), MAX(end_time),
                   SUM(kind = 'llm'), SUM(kind = 'tool'), SUM(status = 'error'),
                   COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0),
                   SUM(cost_usd), SUM(kind = 'llm' AND cost_usd IS NULL AND status = 'ok'), COUNT(*)
            FROM spans WHERE trace_id = ? GROUP BY trace_id
        """

        with self._connect() as db:
            row = db.execute(query, (full,)).fetchone()

            if row is None:
                raise KeyError(f"No trace {trace_id!r} in {self.path}.")

            return self._summary(db, row)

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

    def projects(self) -> list[ProjectSummary]:
        """Every project with traces, most recently active first. Traces with no project are under ``"default"``."""
        query = """
            SELECT COALESCE(project, 'default'), COUNT(DISTINCT trace_id),
                   COUNT(DISTINCT CASE WHEN status = 'error' AND parent_span_id IS NULL THEN trace_id END),
                   SUM(cost_usd), MIN(start_time), MAX(start_time)
            FROM spans GROUP BY COALESCE(project, 'default') ORDER BY MAX(start_time) DESC
        """

        with self._connect() as db:
            info = {row["name"]: row for row in db.execute("SELECT * FROM projects")}
            rows = db.execute(query).fetchall()

        found = []

        for row in rows:
            known = info.get(row[0])
            found.append(ProjectSummary(
                name=row[0], description=known["description"] if known else None, environment=known["environment"] if known else None,
                traces=row[1], errors=row[2], cost_usd=float(row[3]) if row[3] is not None else None,
                first_seen=datetime.fromisoformat(row[4]), last_seen=datetime.fromisoformat(row[5]),
            ))

        return found

    def sessions(self, *, project: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """Conversations (traces sharing a ``session_id``), most recently active first: id, traces, first and last
        time, errors and cost."""
        where = "WHERE session_id IS NOT NULL" + (" AND COALESCE(project, 'default') = ?" if project is not None else "")
        query = f"""
            SELECT session_id, COUNT(DISTINCT trace_id), MIN(start_time), MAX(COALESCE(end_time, start_time)),
                   COUNT(DISTINCT CASE WHEN status = 'error' THEN trace_id END), SUM(cost_usd),
                   COALESCE(SUM(input_tokens), 0) + COALESCE(SUM(output_tokens), 0)
            FROM spans {where} GROUP BY session_id ORDER BY MAX(start_time) DESC LIMIT ?
        """

        with self._connect() as db:
            rows = db.execute(query, (*([project] if project is not None else []), limit)).fetchall()

        return [
            {"session_id": row[0], "traces": row[1], "first_seen": row[2], "last_seen": row[3], "errors": row[4],
             "cost_usd": row[5], "tokens": row[6]}
            for row in rows
        ]

    def usage(self, *, project: str | None = None) -> list[dict[str, Any]]:
        """Totals per span kind and name (each model, tool and agent): calls, errors, duration, tokens and cost."""
        where = "WHERE COALESCE(project, 'default') = ?" if project is not None else ""
        query = f"""
            SELECT kind, name, COUNT(*), SUM(status = 'error'),
                   SUM((julianday(end_time) - julianday(start_time)) * 86400000.0),
                   MAX((julianday(end_time) - julianday(start_time)) * 86400000.0),
                   COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0), SUM(cost_usd),
                   SUM(kind = 'llm' AND cost_usd IS NULL AND status = 'ok')
            FROM spans {where} GROUP BY kind, name ORDER BY kind, COUNT(*) DESC
        """

        with self._connect() as db:
            rows = db.execute(query, (project,) if project is not None else ()).fetchall()

        return [
            {"kind": row[0], "name": row[1], "calls": row[2], "errors": row[3] or 0, "total_ms": row[4] or 0.0,
             "max_ms": row[5] or 0.0, "input_tokens": row[6], "output_tokens": row[7], "cost_usd": row[8], "unpriced": row[9] or 0}
            for row in rows
        ]

    def version(self) -> str:
        """Changes whenever a span or score is written: cheap to ask often (the trace UI polls it)."""
        with self._connect() as db:
            spans = db.execute("SELECT COUNT(*), MAX(start_time), MAX(end_time) FROM spans").fetchone()
            scores = db.execute("SELECT COUNT(*) FROM scores").fetchone()

        return f"{spans[0]}:{spans[1]}:{spans[2]}:{scores[0]}"

    def add_score(
        self,
        trace_id: str,
        name: str,
        value: float | bool | str,
        *,
        span_id: str | None = None,
        source: str = "api",
        comment: str | None = None,
        created_by: str | None = None,
    ) -> Score:
        """Attach a judgement to a trace (or one of its spans). Scores are only ever added, never changed."""
        if not name.strip():
            raise ValueError("A score needs a name.")

        kind = "boolean" if isinstance(value, bool) else "numeric" if isinstance(value, int | float) else "categorical"
        score = Score(
            score_id=f"scr_{uuid.uuid4().hex[:16]}", trace_id=self.resolve(trace_id), span_id=span_id, name=name.strip(),
            value=value, data_type=kind, source=source, comment=comment, created_by=created_by, created_at=datetime.now(UTC),
        )

        with self._connect() as db:
            db.execute(
                "INSERT INTO scores VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (score.score_id, score.trace_id, span_id, score.name, json.dumps(value), kind, source, comment, created_by,
                 score.created_at.isoformat()),
            )

        return score

    def scores(self, trace_id: str | None = None) -> list[Score]:
        """The scores of one trace (or of all traces), oldest first."""
        query = "SELECT * FROM scores" + (" WHERE trace_id = ?" if trace_id is not None else "") + " ORDER BY created_at"
        values = (self.resolve(trace_id),) if trace_id is not None else ()  # before the lock: resolve takes it too

        with self._connect() as db:
            rows = db.execute(query, values).fetchall()

        return [
            Score(score_id=row["score_id"], trace_id=row["trace_id"], span_id=row["span_id"], name=row["name"],
                  value=json.loads(row["value"]), data_type=row["data_type"], source=row["source"], comment=row["comment"],
                  created_by=row["created_by"], created_at=datetime.fromisoformat(row["created_at"]))
            for row in rows
        ]

    def delete(self, trace_id: str) -> int:
        """Delete a trace and its scores; returns how many spans went."""
        full = self.resolve(trace_id)

        with self._connect() as db:
            db.execute("DELETE FROM scores WHERE trace_id = ?", (full,))
            return db.execute("DELETE FROM spans WHERE trace_id = ?", (full,)).rowcount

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
        models = [found[0] for found in db.execute(
            "SELECT name FROM spans WHERE trace_id = ? AND kind = 'llm' GROUP BY name ORDER BY COUNT(*) DESC", (trace_id,))]
        labels = db.execute(
            "SELECT MAX(project), MAX(environment), MAX(session_id) FROM spans WHERE trace_id = ?", (trace_id,)).fetchone()
        tags = attributes.get("tags")
        shown_input = attributes.get("input")

        if shown_input is None and root is not None:  # an agent with input guardrails never stores the raw request
            shown_input = _first_user_message(db, trace_id)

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
            input=shown_input,
            output=attributes.get("output"),
            project=labels[0],
            environment=labels[1],
            session_id=labels[2],
            tags=[str(tag) for tag in tags] if isinstance(tags, list) else [],
            models=models,
            span_count=row[10] or 0,
        )


def _first_user_message(db: sqlite3.Connection, trace_id: str) -> str | None:
    """The first user message the first model call received: the request after guardrails ran."""
    row = db.execute(
        "SELECT attributes FROM spans WHERE trace_id = ? AND kind = 'llm' AND attributes LIKE '%\"messages\": [%' ORDER BY start_time LIMIT 1",
        (trace_id,),
    ).fetchone()

    if row is None:
        return None

    messages = json.loads(row[0]).get("messages")

    for message in messages if isinstance(messages, list) else []:
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            text = content if isinstance(content, str) else " ".join(
                str(block.get("text", "")) for block in content if isinstance(block, dict)
            ) if isinstance(content, list) else None
            return text[:500] if text else None

    return None


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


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
