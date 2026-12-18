"""Conversations in PostgreSQL: shared by every worker and every machine that can reach the database.

    pip install "orqestra[postgres]"

    store = oq.stores.PostgresSessionStore("postgresql://app:secret@db:5432/app")
    agent = oq.Agent("openai:gpt-4o-mini", session_store=store)
    agent.run("My name is Amaka.", session="customer-42")

Two tables are created on first use (``orqestra_sessions`` and ``orqestra_session_messages``; the prefix can be
changed). Each message is one JSONB row, in order. A write locks the session's row, checks the version it read and
adds the messages in one transaction, so two workers can never interleave or lose a turn: the later one gets
``SessionConflictError`` and an ``Agent`` adds its turn after the other's.

The driver is psycopg 3 with its thread-safe pool, called through ``asyncio.to_thread``: it works the same on every
operating system and event loop (psycopg's async mode cannot run on Windows' default loop).
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from orqestra.core.errors import ConfigurationError, SessionConflictError, StorageConnectionError, StorageError
from orqestra.core.messages import Message, message_to_dict, messages_from_dicts
from orqestra.core.protocols import SessionRecord

if TYPE_CHECKING:
    from psycopg import Connection
    from psycopg_pool import ConnectionPool

__all__ = ["PostgresSessionStore"]

_INSTALL = 'pip install "orqestra[postgres]"'
_PREFIX = re.compile(r"^[a-z_][a-z0-9_]{0,40}$")


class PostgresSessionStore:
    """A ``SessionStore`` in PostgreSQL, safe when many workers on many machines write one conversation.

    Args:
        dsn: The connection string, e.g. ``"postgresql://user:password@host:5432/db"``. Ignored when ``pool`` is given.
        pool: Your own ``psycopg_pool.ConnectionPool`` (you open and close it).
        table_prefix: Prefix of the two tables (lowercase letters, digits and ``_``).
        max_connections: Size of the pool this store opens for itself.
        connect_timeout: Seconds to wait for a connection before failing with ``StorageConnectionError``.
        create_tables: Create the tables on first use. Turn off when your migrations own the schema.

    The connection string is never put in an error message or ``repr``: it usually holds a password.
    """

    def __init__(
        self,
        dsn: str | None = None,
        *,
        pool: ConnectionPool[Any] | None = None,
        table_prefix: str = "orqestra_",
        max_connections: int = 10,
        connect_timeout: float = 10.0,
        create_tables: bool = True,
    ) -> None:
        if (dsn is None) == (pool is None):
            raise ConfigurationError("PostgresSessionStore needs either a connection string or a pool (one of them).")

        if not _PREFIX.match(table_prefix):
            raise ConfigurationError(f"table_prefix {table_prefix!r} must be lowercase letters, digits and '_', starting with a letter or '_'.")

        if max_connections < 1 or connect_timeout <= 0:
            raise ConfigurationError("max_connections must be at least 1 and connect_timeout above 0.")

        _require_driver()
        self._dsn = dsn
        self._pool: ConnectionPool[Any] | None = pool
        self._owns_pool = pool is None
        self._max = max_connections
        self._timeout = connect_timeout
        self._create = create_tables
        self._ready = False
        self._guard = threading.Lock()
        self._sessions = f"{table_prefix}sessions"
        self._messages = f"{table_prefix}session_messages"

    # --------------------------------------------------------------- protocol
    async def load(self, session_id: str) -> SessionRecord:
        return await asyncio.to_thread(self._load, session_id)

    async def append(self, session_id: str, messages: Sequence[Message], *, expected_version: int) -> SessionRecord:
        return await asyncio.to_thread(self._append, session_id, list(messages), expected_version)

    async def clear(self, session_id: str) -> None:
        await asyncio.to_thread(self._clear, session_id)

    async def session_ids(self, *, limit: int | None = None) -> list[str]:
        """Stored conversations, most recently changed first."""
        return await asyncio.to_thread(self._session_ids, limit)

    async def aclose(self) -> None:
        """Close the pool this store opened (a pool you passed in is yours to close)."""
        await asyncio.to_thread(self.close)

    def close(self) -> None:
        with self._guard:
            if self._owns_pool and self._pool is not None:
                self._pool.close()
                self._pool = None
                self._ready = False

    # ----------------------------------------------------------------- blocking
    def _load(self, session_id: str) -> SessionRecord:
        with self._connection("load") as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")  # one consistent snapshot
            head = conn.execute(f"SELECT version, updated_at FROM {self._sessions} WHERE session_id = %s", (session_id,)).fetchone()

            if head is None:
                return SessionRecord(session_id=session_id)

            rows = conn.execute(f"SELECT message FROM {self._messages} WHERE session_id = %s ORDER BY position", (session_id,)).fetchall()

        return SessionRecord(session_id=session_id, messages=messages_from_dicts([_json(row[0]) for row in rows]), version=head[0], updated_at=head[1])

    def _append(self, session_id: str, messages: list[Message], expected_version: int) -> SessionRecord:
        from psycopg.types.json import Jsonb

        now = datetime.now(UTC)
        encoded = [Jsonb(message_to_dict(message)) for message in messages]

        with self._connection("append") as conn, conn.transaction():
            # Make the row exist, then lock it: concurrent writers of one session queue here.
            conn.execute(
                f"INSERT INTO {self._sessions} (session_id, version, updated_at) VALUES (%s, 0, %s) ON CONFLICT (session_id) DO NOTHING",
                (session_id, now),
            )
            row = conn.execute(f"SELECT version FROM {self._sessions} WHERE session_id = %s FOR UPDATE", (session_id,)).fetchone()
            version = int(row[0]) if row is not None else 0

            if version != expected_version:
                raise SessionConflictError(session_id=session_id, expected=expected_version, actual=version, backend="postgres")

            start = conn.execute(f"SELECT COALESCE(MAX(position) + 1, 0) FROM {self._messages} WHERE session_id = %s", (session_id,)).fetchone()
            first = int(start[0]) if start is not None else 0

            with conn.cursor() as cursor:
                cursor.executemany(
                    f"INSERT INTO {self._messages} (session_id, position, message) VALUES (%s, %s, %s)",
                    [(session_id, first + offset, value) for offset, value in enumerate(encoded)],
                )

            conn.execute(f"UPDATE {self._sessions} SET version = %s, updated_at = %s WHERE session_id = %s", (version + 1, now, session_id))

        return self._load(session_id)

    def _clear(self, session_id: str) -> None:
        with self._connection("clear") as conn, conn.transaction():
            conn.execute(f"DELETE FROM {self._messages} WHERE session_id = %s", (session_id,))
            conn.execute(f"DELETE FROM {self._sessions} WHERE session_id = %s", (session_id,))

    def _session_ids(self, limit: int | None) -> list[str]:
        query = f"SELECT session_id FROM {self._sessions} ORDER BY updated_at DESC"
        query += f" LIMIT {int(limit)}" if limit is not None else ""

        with self._connection("read") as conn:
            return [row[0] for row in conn.execute(query).fetchall()]

    # ------------------------------------------------------------ connections
    @contextmanager
    def _connection(self, operation: str) -> Iterator[Connection[Any]]:
        """A pooled connection; driver errors become ``StorageError`` (never with the connection string in them)."""
        import psycopg
        from psycopg_pool import PoolTimeout

        try:
            pool = self._ready_pool()

            with pool.connection(timeout=self._timeout) as conn:
                yield conn
        except (SessionConflictError, ConfigurationError):
            raise
        except (PoolTimeout, psycopg.OperationalError) as exc:
            raise StorageConnectionError(
                f"Could not reach PostgreSQL during {operation} ({type(exc).__name__}).", backend="postgres", operation=operation
            ) from None
        except psycopg.Error as exc:
            raise StorageError(f"PostgreSQL {operation} failed: {type(exc).__name__}: {exc}", backend="postgres", operation=operation, raw_error=exc) from None

    def _ready_pool(self) -> ConnectionPool[Any]:
        with self._guard:
            if self._pool is None:
                from psycopg_pool import ConnectionPool

                pool: ConnectionPool[Any] = ConnectionPool(self._dsn or "", min_size=1, max_size=self._max, open=False, timeout=self._timeout)
                pool.open(wait=True, timeout=self._timeout)
                self._pool = pool

            if self._create and not self._ready:
                with self._pool.connection(timeout=self._timeout) as conn, conn.transaction():
                    conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (self._sessions,))  # two workers starting at once
                    conn.execute(f"CREATE TABLE IF NOT EXISTS {self._sessions} (session_id TEXT PRIMARY KEY, version BIGINT NOT NULL, updated_at TIMESTAMPTZ NOT NULL)")
                    conn.execute(
                        f"CREATE TABLE IF NOT EXISTS {self._messages} "
                        "(session_id TEXT NOT NULL, position BIGINT NOT NULL, message JSONB NOT NULL, PRIMARY KEY (session_id, position))"
                    )
                    conn.execute(f"CREATE INDEX IF NOT EXISTS {self._sessions}_updated ON {self._sessions} (updated_at DESC)")

                self._ready = True

            return self._pool

    def __repr__(self) -> str:
        return f"PostgresSessionStore(tables=({self._sessions!r}, {self._messages!r}))"


def _json(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else json.loads(value)


def _require_driver() -> None:
    try:
        import psycopg  # noqa: F401
        import psycopg_pool  # noqa: F401
    except ImportError as exc:
        raise ConfigurationError(f"PostgresSessionStore needs psycopg and psycopg_pool: {_INSTALL}") from exc
