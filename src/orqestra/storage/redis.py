"""Conversations in Redis: fast, shared by every worker, and able to expire on their own.

    pip install "orqestra[redis]"

    store = oq.stores.RedisSessionStore("redis://localhost:6379/0", ttl=30 * 24 * 3600)   # forget after 30 quiet days
    agent = oq.Agent("openai:gpt-4o-mini", session_store=store)
    agent.run("My name is Amaka.", session="customer-42")

Each session is a list of JSON messages and a small hash holding its version. A write runs as one Lua script inside
Redis: it checks the version, adds the messages and raises the version, all or nothing. Two workers can never
interleave or lose a turn; the later one gets ``SessionConflictError`` and an ``Agent`` adds its turn after the other's.

Both keys of a session share a hash tag (``{session id}``), so the store also works on Redis Cluster.
"""

from __future__ import annotations

import asyncio
import json
import weakref
from collections.abc import Sequence
from datetime import UTC, datetime
from types import TracebackType
from typing import TYPE_CHECKING, Any

from orqestra.core.errors import ConfigurationError, SessionConflictError, StorageConnectionError, StorageError
from orqestra.core.messages import Message, message_to_dict, messages_from_dicts
from orqestra.core.protocols import SessionRecord

if TYPE_CHECKING:
    from redis.asyncio import Redis

__all__ = ["RedisSessionStore"]

_INSTALL = 'pip install "orqestra[redis]"'

# KEYS: messages list, meta hash. ARGV: expected version, now (ISO), ttl seconds (0 = none), then the messages.
_APPEND = """
local version = tonumber(redis.call('HGET', KEYS[2], 'version') or '0')
if version ~= tonumber(ARGV[1]) then
  return {0, version}
end
for i = 4, #ARGV do
  redis.call('RPUSH', KEYS[1], ARGV[i])
end
redis.call('HSET', KEYS[2], 'version', version + 1, 'updated_at', ARGV[2])
local ttl = tonumber(ARGV[3])
if ttl > 0 then
  redis.call('EXPIRE', KEYS[1], ttl)
  redis.call('EXPIRE', KEYS[2], ttl)
end
return {1, version + 1}
"""


class RedisSessionStore:
    """A ``SessionStore`` in Redis, safe when many workers write one conversation.

    Args:
        url: e.g. ``"redis://localhost:6379/0"`` or ``"rediss://..."`` for TLS. Ignored when ``client`` is given.
        client: Your own ``redis.asyncio.Redis`` client (used as it is, on its event loop).
        prefix: Start of every key this store writes.
        ttl: Seconds a conversation is kept after its last message (``None``: forever). Each new turn restarts it.

    The URL is never put in an error message or ``repr``: it can hold a password.
    """

    def __init__(self, url: str | None = None, *, client: Redis | None = None, prefix: str = "orqestra:", ttl: float | None = None) -> None:
        if (url is None) == (client is None):
            raise ConfigurationError("RedisSessionStore needs either a URL or a client (one of them).")

        if ttl is not None and ttl < 1:
            raise ConfigurationError("RedisSessionStore ttl must be at least 1 second (or None to keep forever).")

        _require_driver()
        self._url = url
        self._client = client
        self._prefix = prefix
        self._ttl = int(ttl) if ttl is not None else 0
        self._clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Redis] = weakref.WeakKeyDictionary()

    # --------------------------------------------------------------- protocol
    async def load(self, session_id: str) -> SessionRecord:
        messages_key, meta_key = self._keys(session_id)

        async with self._call("load") as redis, redis.pipeline(transaction=True) as pipe:  # one consistent snapshot
            pipe.hgetall(meta_key)
            pipe.lrange(messages_key, 0, -1)
            meta, rows = await pipe.execute()

        if not meta:
            return SessionRecord(session_id=session_id)

        meta = {_text(key): _text(value) for key, value in meta.items()}
        messages = messages_from_dicts([json.loads(row) for row in rows])

        return SessionRecord(session_id=session_id, messages=messages, version=int(meta["version"]), updated_at=datetime.fromisoformat(meta["updated_at"]))

    async def append(self, session_id: str, messages: Sequence[Message], *, expected_version: int) -> SessionRecord:
        encoded = [json.dumps(message_to_dict(message), ensure_ascii=False) for message in messages]
        now = datetime.now(UTC).isoformat()

        async with self._call("append") as redis:
            done, version = await redis.eval(_APPEND, 2, *self._keys(session_id), expected_version, now, self._ttl, *encoded)

            if not int(done):
                raise SessionConflictError(session_id=session_id, expected=expected_version, actual=int(version), backend="redis")

            await redis.zadd(self._index, {session_id: datetime.now(UTC).timestamp()})

        return await self.load(session_id)

    async def clear(self, session_id: str) -> None:
        async with self._call("clear") as redis:
            await redis.delete(*self._keys(session_id))
            await redis.zrem(self._index, session_id)

    async def session_ids(self, *, limit: int | None = None) -> list[str]:
        """Stored conversations, most recently changed first (expired ones are left out)."""
        async with self._call("read") as redis:
            found = [_text(value) for value in await redis.zrevrange(self._index, 0, -1)]
            alive = [bool(exists) for exists in await asyncio.gather(*(redis.exists(self._keys(sid)[1]) for sid in found))]
            stale = [sid for sid, ok in zip(found, alive, strict=True) if not ok]

            if stale:
                await redis.zrem(self._index, *stale)

        ids = [sid for sid, ok in zip(found, alive, strict=True) if ok]

        return ids[:limit] if limit is not None else ids

    async def aclose(self) -> None:
        """Close the connections this store opened (a client you passed in is yours to close)."""
        clients = list(self._clients.values())
        self._clients.clear()

        for client in clients:
            await client.aclose()

    # ---------------------------------------------------------------- helpers
    def _keys(self, session_id: str) -> tuple[str, str]:
        tag = "{" + session_id.replace("{", "(").replace("}", ")") + "}"

        return f"{self._prefix}session:{tag}:messages", f"{self._prefix}session:{tag}:meta"

    @property
    def _index(self) -> str:
        return f"{self._prefix}sessions"

    def _call(self, operation: str) -> _Call:
        return _Call(self, operation)

    def _redis(self) -> Redis:
        if self._client is not None:
            return self._client

        loop = asyncio.get_running_loop()
        client = self._clients.get(loop)

        if client is None:
            from redis.asyncio import Redis

            client = Redis.from_url(self._url or "", socket_connect_timeout=10, health_check_interval=30)
            self._clients[loop] = client

        return client

    def __repr__(self) -> str:
        return f"RedisSessionStore(prefix={self._prefix!r}, ttl={self._ttl or None})"


class _Call:
    """One operation; driver errors become ``StorageError`` (never with the URL in them)."""

    def __init__(self, store: RedisSessionStore, operation: str) -> None:
        self._store = store
        self._operation = operation

    async def __aenter__(self) -> Redis:
        return self._store._redis()

    async def __aexit__(self, kind: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> None:
        from redis.exceptions import ConnectionError as RedisConnectionError
        from redis.exceptions import RedisError
        from redis.exceptions import TimeoutError as RedisTimeoutError

        if isinstance(exc, (RedisConnectionError, RedisTimeoutError, OSError)):
            raise StorageConnectionError(
                f"Could not reach Redis during {self._operation} ({type(exc).__name__}).", backend="redis", operation=self._operation
            ) from None

        if isinstance(exc, RedisError):
            raise StorageError(f"Redis {self._operation} failed: {type(exc).__name__}: {exc}", backend="redis", operation=self._operation, raw_error=exc) from None


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _require_driver() -> None:
    try:
        import redis.asyncio  # noqa: F401
    except ImportError as exc:
        raise ConfigurationError(f"RedisSessionStore needs the redis package: {_INSTALL}") from exc
