"""SQLite stores: one budget and one idempotency record shared by every worker on a machine.

Use them when several processes (web workers, queue consumers, cron jobs) must
respect the same budget or must never repeat the same payment. Every
check-and-write runs in an ``IMMEDIATE`` transaction, so it is atomic across
processes; the file uses write-ahead logging and full sync, so a committed record
survives a crash or a power cut. Python's own ``sqlite3``: nothing to install.

For workers on several machines, use a networked store with the same protocol
(Redis or Postgres; planned).

>>> budget = oq.Budget(max_cost_usd=50, name="tenant:acme", store=oq.stores.SQLiteBudgetStore("state.db"))
>>> executor = ToolExecutor(tools, idempotency=oq.stores.SQLiteIdempotencyStore("state.db"))
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from orqestra.core.errors import StorageConnectionError, StorageError
from orqestra.core.ids import new_id
from orqestra.core.protocols import IdempotencyRecord
from orqestra.core.stores import budget_fits

__all__ = ["SQLiteBudgetStore", "SQLiteIdempotencyStore"]


class _Database:
    """One SQLite file: a connection per thread, transactions that lock for writing up front."""

    def __init__(self, path: str | os.PathLike[str], *, timeout: float, schema: str) -> None:
        self.path = os.fspath(path)

        if self.path == ":memory:" or self.path.startswith("file::memory:"):
            raise ValueError(
                "A SQLite store needs a file: an in-memory SQLite database is private to one connection, so it "
                "could not be shared. Use InMemoryBudgetStore or InMemoryIdempotencyStore for one process."
            )
        self.timeout = timeout
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._lock = threading.Lock()

        try:  # executescript manages its own transaction; CREATE ... IF NOT EXISTS is safe when processes race
            self.connection().executescript(schema)
        except sqlite3.Error as exc:
            raise StorageError(f"Could not prepare {self.path}: {exc}", backend="sqlite", operation="create", raw_error=exc) from exc

    def connection(self) -> sqlite3.Connection:
        connection: sqlite3.Connection | None = getattr(self._local, "connection", None)

        if connection is None:
            try:
                connection = sqlite3.connect(self.path, timeout=self.timeout, isolation_level=None, check_same_thread=False)
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute("PRAGMA synchronous=FULL")
            except sqlite3.Error as exc:
                raise StorageConnectionError(f"Cannot open {self.path}: {exc}", backend="sqlite", operation="connect", raw_error=exc) from exc

            self._local.connection = connection

            with self._lock:
                self._connections.append(connection)

        return connection

    @contextmanager
    def transaction(self, operation: str) -> Iterator[sqlite3.Connection]:
        connection = self.connection()

        try:
            connection.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise StorageConnectionError(
                f"{self.path} is busy or locked ({exc}).", backend="sqlite", operation=operation, raw_error=exc
            ) from exc

        try:
            yield connection
        except BaseException:
            connection.execute("ROLLBACK")

            raise

        try:
            connection.execute("COMMIT")
        except sqlite3.Error as exc:
            raise StorageError(f"Could not save to {self.path}: {exc}", backend="sqlite", operation=operation, raw_error=exc) from exc

    def read(self, sql: str, parameters: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        try:
            return self.connection().execute(sql, parameters).fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"Could not read {self.path}: {exc}", backend="sqlite", operation="read", raw_error=exc) from exc

    def close(self) -> None:
        with self._lock:
            for connection in self._connections:
                connection.close()

            self._connections.clear()

        self._local = threading.local()


# ============================================================================
# BUDGET
# ============================================================================

_BUDGET_SCHEMA = """
CREATE TABLE IF NOT EXISTS budget_used (
    name TEXT NOT NULL,
    counter TEXT NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (name, counter)
);
CREATE TABLE IF NOT EXISTS budget_holds (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    amounts TEXT NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS budget_holds_by_name ON budget_holds (name, expires_at);
"""


class SQLiteBudgetStore:
    """A ``BudgetStore`` in a SQLite file, shared by every process that opens it.

    Args:
        path: The database file (created if missing). It may hold other Orqestra tables too.
        timeout: Seconds to wait for another process's write before failing.
        clock: Wall-clock time in seconds, for hold expiry (``time.time`` by default).
    """

    def __init__(self, path: str | os.PathLike[str], *, timeout: float = 30.0, clock: Callable[[], float] = time.time) -> None:
        self._db = _Database(path, timeout=timeout, schema=_BUDGET_SCHEMA)
        self._clock = clock

    @property
    def path(self) -> str:
        return self._db.path

    @staticmethod
    def _sums(rows: list[tuple[Any, ...]]) -> dict[str, float]:
        total: dict[str, float] = {}

        for (encoded,) in rows:
            for counter, value in json.loads(encoded).items():
                total[counter] = total.get(counter, 0.0) + float(value)

        return total

    def reserve(
        self, name: str, amounts: Mapping[str, float], limits: Mapping[str, float], *, ttl_seconds: float
    ) -> str | None:
        now = self._clock()

        with self._db.transaction("reserve") as db:
            db.execute("DELETE FROM budget_holds WHERE name = ? AND expires_at <= ?", (name, now))
            used = {counter: value for counter, value in db.execute("SELECT counter, value FROM budget_used WHERE name = ?", (name,))}
            held = self._sums(db.execute("SELECT amounts FROM budget_holds WHERE name = ?", (name,)).fetchall())

            if not budget_fits(used, held, amounts, limits):
                return None

            hold = new_id("hold")
            db.execute(
                "INSERT INTO budget_holds (id, name, amounts, expires_at) VALUES (?, ?, ?, ?)",
                (hold, name, json.dumps({k: float(v) for k, v in amounts.items()}), now + ttl_seconds),
            )

            return hold

    def commit(self, name: str, used: Mapping[str, float], *, hold: str | None = None) -> None:
        with self._db.transaction("commit") as db:
            if hold is not None:
                db.execute("DELETE FROM budget_holds WHERE id = ?", (hold,))

            db.executemany(
                "INSERT INTO budget_used (name, counter, value) VALUES (?, ?, ?) "
                "ON CONFLICT (name, counter) DO UPDATE SET value = value + excluded.value",
                [(name, counter, float(value)) for counter, value in used.items() if value],
            )

    def totals(self, name: str) -> tuple[dict[str, float], dict[str, float]]:
        used = {counter: float(value) for counter, value in self._db.read("SELECT counter, value FROM budget_used WHERE name = ?", (name,))}
        held = self._sums(self._db.read("SELECT amounts FROM budget_holds WHERE name = ? AND expires_at > ?", (name, self._clock())))

        return used, held

    def reset(self, name: str) -> None:
        with self._db.transaction("reset") as db:
            db.execute("DELETE FROM budget_used WHERE name = ?", (name,))
            db.execute("DELETE FROM budget_holds WHERE name = ?", (name,))

    def close(self) -> None:
        """Close this process's connections (they reopen if the store is used again)."""
        self._db.close()

    def __repr__(self) -> str:
        return f"SQLiteBudgetStore({self.path!r})"


# ============================================================================
# IDEMPOTENCY
# ============================================================================

_IDEMPOTENCY_SCHEMA = """
CREATE TABLE IF NOT EXISTS idempotency (
    key TEXT PRIMARY KEY,
    tool_name TEXT NOT NULL,
    status TEXT NOT NULL,
    arguments TEXT NOT NULL,
    result TEXT,
    run_id TEXT,
    token TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT
);
"""

_COLUMNS = "key, tool_name, status, arguments, result, run_id, token, started_at, finished_at"


def _record(row: tuple[Any, ...]) -> IdempotencyRecord:
    key, tool_name, status, arguments, result, run_id, token, started_at, finished_at = row

    return IdempotencyRecord(
        key=key,
        tool_name=tool_name,
        status=status,
        arguments=json.loads(arguments),
        result=None if result is None else json.loads(result),
        run_id=run_id,
        token=token,
        started_at=datetime.fromisoformat(started_at),
        finished_at=None if finished_at is None else datetime.fromisoformat(finished_at),
    )


class SQLiteIdempotencyStore:
    """An ``IdempotencyStore`` in a SQLite file, shared by every process that opens it.

    A record written here survives a crash: a payment claimed before the process
    died is still ``started`` after the restart, so it is checked, never repeated.

    Args:
        path: The database file (created if missing).
        timeout: Seconds to wait for another process's write before failing.
        clock: Gives ``now()`` for record times (the system clock by default).
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        timeout: float = 30.0,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._db = _Database(path, timeout=timeout, schema=_IDEMPOTENCY_SCHEMA)
        self._now = clock

    @property
    def path(self) -> str:
        return self._db.path

    def claim(self, key: str, *, tool_name: str, arguments: Mapping[str, Any], run_id: str | None) -> IdempotencyRecord | None:
        with self._db.transaction("claim") as db:
            row = db.execute(f"SELECT {_COLUMNS} FROM idempotency WHERE key = ?", (key,)).fetchone()

            if row is not None:
                return _record(row)

            db.execute(
                "INSERT INTO idempotency (key, tool_name, status, arguments, run_id, token, started_at) VALUES (?, ?, 'started', ?, ?, ?, ?)",
                (key, tool_name, json.dumps(dict(arguments), default=str), run_id, new_id("claim"), self._now().isoformat()),
            )

            return None

    def take_over(self, key: str, *, token: str, run_id: str | None) -> IdempotencyRecord | None:
        with self._db.transaction("take_over") as db:
            changed = db.execute(
                "UPDATE idempotency SET token = ?, run_id = ?, started_at = ? WHERE key = ? AND status = 'started' AND token = ?",
                (new_id("claim"), run_id, self._now().isoformat(), key, token),
            ).rowcount

            if changed != 1:
                return None

            row = db.execute(f"SELECT {_COLUMNS} FROM idempotency WHERE key = ?", (key,)).fetchone()

        return _record(row)

    def complete(self, key: str, result: Mapping[str, Any]) -> None:
        now = self._now().isoformat()

        with self._db.transaction("complete") as db:
            db.execute(
                "INSERT INTO idempotency (key, tool_name, status, arguments, result, token, started_at, finished_at) "
                "VALUES (?, '', 'completed', '{}', ?, ?, ?, ?) "
                "ON CONFLICT (key) DO UPDATE SET status = 'completed', result = excluded.result, finished_at = excluded.finished_at",
                (key, json.dumps(dict(result), default=str), new_id("claim"), now, now),
            )

    def release(self, key: str) -> None:
        with self._db.transaction("release") as db:
            db.execute("DELETE FROM idempotency WHERE key = ?", (key,))

    def get(self, key: str) -> IdempotencyRecord | None:
        rows = self._db.read(f"SELECT {_COLUMNS} FROM idempotency WHERE key = ?", (key,))

        return _record(rows[0]) if rows else None

    def unresolved(self) -> list[IdempotencyRecord]:
        """Every action still ``started``: in progress, or cut off and waiting for someone to resolve it."""
        return [_record(row) for row in self._db.read(f"SELECT {_COLUMNS} FROM idempotency WHERE status = 'started' ORDER BY started_at")]

    def close(self) -> None:
        """Close this process's connections (they reopen if the store is used again)."""
        self._db.close()

    def __repr__(self) -> str:
        return f"SQLiteIdempotencyStore({self.path!r})"
