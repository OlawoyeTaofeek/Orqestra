"""``QdrantStore``: Qdrant as a vector store. ``pip install "orqestra[qdrant]"``.

    QdrantStore(url="http://localhost:6333")                       # a Qdrant server (Docker: qdrant/qdrant)
    QdrantStore(url="https://xyz.cloud.qdrant.io", api_key=...)    # Qdrant Cloud (or QDRANT_API_KEY in the environment)
    QdrantStore(host="localhost", prefer_grpc=True)                # a server over gRPC (port 6334)
    QdrantStore(path="./qdrant-data")                              # Qdrant's local mode: a folder, no server
    QdrantStore()                                                  # local mode in memory, for tests

What it uses of Qdrant:

* **Dense search** with HNSW, filters applied during the search (not after), so a filter never shortens the results.
* **Keyword search ranked by Qdrant itself (BM25)**, so a knowledge base needs no keyword index beside it:

  - ``keyword="text"``: a full-text index on the chunk text with BM25 scoring, queried with ``TextQuery``. Qdrant
    tokenizes and ranks. Needs Qdrant 1.20 or later (and works in local mode).
  - ``keyword="sparse"``: BM25 sparse vectors with Qdrant's IDF modifier. Orqestra writes each word's term
    frequency, Qdrant applies the inverse document frequency of the whole collection. Works on Qdrant 1.10 or later.
  - ``keyword="auto"`` (the default): ``"text"`` on Qdrant 1.20 or later, else ``"sparse"``. Chosen when a collection
    is created and kept in its metadata, so a collection keeps working after a server upgrade.
  - ``keyword=None``: no keyword ranking (a knowledge base then needs ``keyword_index=`` for keyword search).

  Words are matched as written, diacritics kept ("ọjà" is not "oja"), with no English stemming.
* **Payload indexes.** Qdrant Cloud turns on strict mode for new collections: filtering, counting or deleting on a
  field without an index is refused. A knowledge base indexes the fields it filters on (document id, chunk number,
  tenant) when it creates a collection; ``create_index`` adds others. With ``auto_index=True`` (the default), a
  filter refused for a missing index creates that index and runs again, once per field.
* **Tenants**: the tenant field gets a keyword index with ``is_tenant=True``, so Qdrant stores each tenant's points
  together and a tenant's search reads only its own.
* **Ids**: Qdrant accepts only UUIDs and whole numbers, so other ids become a fixed UUID and the original is kept in
  the payload; you always see your own ids.
* **Retries**: a refused connection, a timeout, a rate limit (429) or a busy server (502, 503, 504) is retried with
  backoff (``retries=``). Every call is safe to repeat: writes are upserts by id.
* With the cosine metric Qdrant stores vectors normalised to length 1, so returned vectors are normalised.
* The embedding model's name is kept in Qdrant's collection metadata.

Each point's payload is ``{"page_content": "the text", "metadata": {...}}``, the layout LangChain uses, with your
keys and Orqestra's own (``_document``, ``_source``, ``_chunk``, the original id ``_oq_id`` ...) inside ``metadata``.
Filters are written with your key names (``F("page") >= 2``); the store adds the ``metadata.`` prefix. In Qdrant's
own client or dashboard, write it yourself (``metadata.page``). Collections written by an earlier version, with a
flat payload and the text in ``_oq_text``, are still read and written that way; drop and add again to convert one.
"""

from __future__ import annotations

import asyncio
import functools
import os
import re
import uuid
import warnings
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal

from orqestra.core.errors import (
    EmbeddingMismatchError,
    KnowledgeError,
    ProviderNotInstalledError,
    StorageConnectionError,
    StorageError,
)
from orqestra.knowledge.filters import And, Compare, Filter, Not, Or, Scalar
from orqestra.knowledge.keyword import sparse_document, sparse_query
from orqestra.knowledge.stores.base import (
    INDEX_KINDS,
    CollectionInfo,
    IndexKind,
    Match,
    Metric,
    StoreCapabilities,
    VectorRecord,
    check_collection_name,
    check_filter,
    check_k,
    check_metric,
    check_records,
)

__all__ = ["KeywordMode", "QdrantStore"]

KeywordMode = Literal["auto", "text", "sparse"]

_ID = "_oq_id"
_TEXT = "page_content"
_META = "metadata"
_FLAT_TEXT = "_oq_text"  # the text key of collections written before the nested layout
_LAYOUT = "oq_layout"  # collection metadata: "nested" for {page_content, metadata}
_SPARSE = "oq-bm25"
_MODE = "oq_keyword"  # collection metadata: "text", "sparse" or "none"
_NAMESPACE = uuid.UUID("0b6c2a8e-3f4d-4e1a-9c7b-5d2e8f1a6b40")
_PAGE = 256
_TEXT_QUERY_SINCE = (1, 20)
_RETRY_STATUS = frozenset({429, 502, 503, 504})
_MISSING_INDEX = re.compile(r'[Ii]ndex required but not found for \\*"([^"\\]+)\\*" of one of the following types: \[([^\]]*)\]')
_INDEX_PREFERENCE = ("keyword", "bool", "float", "integer")


def _models() -> Any:
    try:
        from qdrant_client import models
    except ImportError as exc:
        raise ProviderNotInstalledError(
            "The Qdrant store needs the qdrant-client package. Install it with: pip install \"orqestra[qdrant]\"",
            provider="qdrant",
            package="qdrant-client",
        ) from exc

    if not hasattr(models, "TextQuery") or not hasattr(models, "TextScoringParams"):
        # Collection metadata needs qdrant-client 1.16, Qdrant's own BM25 queries 1.20. An older client fails later with
        # "Unknown arguments: ['metadata']", which reads like a server problem; say what it is now.
        from importlib.metadata import PackageNotFoundError, version

        try:
            installed = version("qdrant-client")
        except PackageNotFoundError:  # pragma: no cover - imported above, so it is installed
            installed = "unknown"

        raise ProviderNotInstalledError(
            f"The Qdrant store needs qdrant-client 1.20 or later; {installed} is installed. "
            "Upgrade it with: pip install -U \"qdrant-client>=1.20\" (langchain-qdrant 1.2 pins qdrant-client<1.16; "
            "langchain-qdrant 1.1 works with 1.20).",
            provider="qdrant",
            package="qdrant-client",
        )

    return models


def _point_id(record_id: str) -> str:
    """Qdrant's id for ``record_id``: the same UUID if it is one, else a fixed UUID made from it."""
    try:
        return str(uuid.UUID(record_id))
    except ValueError:
        return str(uuid.uuid5(_NAMESPACE, record_id))


def _version(text: str | None) -> tuple[int, int]:
    found = re.match(r"(\d+)\.(\d+)", text or "")

    return (int(found.group(1)), int(found.group(2))) if found else (0, 0)


def _status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)

    return status if isinstance(status, int) else None


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, ConnectionError | TimeoutError):
        return True

    if _status(exc) in _RETRY_STATUS:
        return True

    kind = type(exc).__name__
    code_name = _grpc_code(exc)

    return "Connect" in kind or "Timeout" in kind or "ResponseHandling" in kind or code_name in {"UNAVAILABLE", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED"}


def _grpc_code(exc: BaseException) -> str:
    code = getattr(exc, "code", None)

    try:
        value = code() if callable(code) else code
    except Exception:  # noqa: BLE001 - not a gRPC error
        return ""

    return str(getattr(value, "name", ""))


def _is_not_found(exc: BaseException) -> bool:
    return _status(exc) == 404 or (isinstance(exc, ValueError) and "not found" in str(exc).lower()) or _grpc_code(exc) == "NOT_FOUND"


class _Collection:
    """What the store remembers about a collection: it never changes while the collection exists."""

    __slots__ = ("indexed", "info", "mode", "nested")

    def __init__(self, info: CollectionInfo, mode: str, indexed: set[str], nested: bool) -> None:
        self.info = info
        self.mode = mode
        self.indexed = indexed
        self.nested = nested

    @property
    def prefix(self) -> str:
        """What goes before a metadata key to reach it in the payload."""
        return f"{_META}." if self.nested else ""

    @property
    def text_key(self) -> str:
        return _TEXT if self.nested else _FLAT_TEXT


class QdrantStore:
    """A vector store on Qdrant.

    Args:
        url: A Qdrant server's address (``http://localhost:6333``, ``https://xyz.cloud.qdrant.io``).
        api_key: For Qdrant Cloud or a server with an API key. Defaults to the ``QDRANT_API_KEY`` environment variable
            when a server is used.
        host: A server's host name, instead of ``url``.
        port: The server's REST port.
        grpc_port: The server's gRPC port.
        prefer_grpc: Talk to the server over gRPC (faster for large batches).
        https: Use HTTPS with ``host`` (``url`` says it itself).
        path: A folder for local mode (data saved, no server). Leave out ``url``, ``host`` and ``path`` for local mode
            in memory.
        client: An ``AsyncQdrantClient`` you built yourself (the connection options are then ignored).
        timeout: Seconds per request to a server.
        keyword: How keyword search is ranked by Qdrant: ``"auto"``, ``"text"``, ``"sparse"`` or ``None`` (see the
            module docs).
        auto_index: Create a missing payload index when Qdrant refuses a filter for lack of one, then run again.
        retries: Extra attempts after a connection failure, a timeout, a rate limit or a busy server.
        on_disk: Keep vectors on disk instead of in memory (for collections larger than the server's memory).
        bm25_avg_len: The expected words per chunk, for BM25 length normalisation in ``"sparse"`` mode.
    """

    name = "qdrant"

    def __init__(
        self,
        url: str | None = None,
        *,
        api_key: str | None = None,
        host: str | None = None,
        port: int = 6333,
        grpc_port: int = 6334,
        prefer_grpc: bool = False,
        https: bool | None = None,
        path: str | os.PathLike[str] | None = None,
        client: Any = None,
        timeout: float = 30.0,
        keyword: KeywordMode | None = "auto",
        auto_index: bool = True,
        retries: int = 3,
        on_disk: bool = False,
        bm25_avg_len: float = 256.0,
    ) -> None:
        """Set up the client. See the class documentation for the arguments."""
        self._models = _models()

        if keyword not in ("auto", "text", "sparse", None):
            raise ValueError(f"keyword must be 'auto', 'text', 'sparse' or None, not {keyword!r}.")

        if retries < 0:
            raise ValueError("retries must be 0 or more.")

        server = bool(url or host)
        self._connection: dict[str, Any] | None = None   # what sync_client needs to reach the same server
        self._sync_client: Any = None

        if client is None:
            from qdrant_client import AsyncQdrantClient

            if server:
                key = api_key or os.environ.get("QDRANT_API_KEY") or None
                self._connection = {
                    "url": url,
                    "host": host,
                    "port": port,
                    "grpc_port": grpc_port,
                    "prefer_grpc": prefer_grpc,
                    "https": https,
                    "api_key": key,
                    "timeout": int(timeout),
                    "check_compatibility": False,  # version() checks the server itself; the client's check warns over gRPC
                }
                client = AsyncQdrantClient(**self._connection)
            elif path is not None:
                client = AsyncQdrantClient(path=os.fspath(path))
            else:
                client = AsyncQdrantClient(location=":memory:")

        self.client = client
        self.url = url or (f"{'https' if https else 'http'}://{host}:{port}" if host else None)
        self.keyword = keyword
        self.auto_index = auto_index
        self.retries = retries
        self.on_disk = on_disk
        self.bm25_avg_len = bm25_avg_len
        self._local = type(getattr(client, "_client", None)).__name__ == "AsyncQdrantLocal"
        self._collections: dict[str, _Collection] = {}
        self._server_version: tuple[int, int] | None = None
        persistent = server or path is not None or (client is not None and not self._local and not (url or host or path))
        self.capabilities = StoreCapabilities(keyword=keyword is not None, persistent=persistent, max_batch=_PAGE)

    # -------------------------------------------------------------- calls, retries and errors
    def _error(self, operation: str, exc: BaseException) -> Exception:
        if _is_transient(exc):
            where = self.url or "local mode"
            return StorageConnectionError(
                f"Could not reach Qdrant at {where} ({operation}, after {self.retries + 1} attempts): {type(exc).__name__}: {exc}".rstrip(": "),
                backend=self.name,
                operation=operation,
                raw_error=exc,
            )

        if _status(exc) in (401, 403):
            return StorageConnectionError(
                f"Qdrant refused the API key ({operation}): check api_key or QDRANT_API_KEY, and that the key may use this collection.",
                backend=self.name,
                operation=operation,
                raw_error=exc,
            )

        detail = str(getattr(exc, "content", b"") or b"", "utf-8", "replace") if isinstance(getattr(exc, "content", None), bytes) else ""

        return StorageError(f"Qdrant failed ({operation}): {exc}{' ' + detail if detail and detail not in str(exc) else ''}", backend=self.name, operation=operation, raw_error=exc)

    async def _call(self, operation: str, make: Callable[[], Awaitable[Any]], *, collection: str | None = None) -> Any:
        """Run ``make()``, retrying transient failures, and creating a missing payload index once per field."""
        attempt = 0
        indexed: set[str] = set()

        while True:
            try:
                return await make()
            except (KnowledgeError, StorageError):
                raise
            except Exception as exc:
                missing = _MISSING_INDEX.search(f"{exc} {getattr(exc, 'content', b'')!r}")
                offered = [t.strip().strip("'\"").lower() for t in missing.group(2).split(",")] if missing else []
                kind = next((k for k in _INDEX_PREFERENCE if k in offered), None)

                if missing and collection is not None and self.auto_index and missing.group(1) not in indexed:
                    field = missing.group(1)

                    if kind is not None:
                        indexed.add(field)
                        await self.create_index(collection, field.removeprefix(f"{_META}."), kind)  # type: ignore[arg-type]
                        continue

                if missing:
                    raise KnowledgeError(
                        f"Qdrant refused to filter on '{missing.group(1)}': the collection has strict mode on and no index "
                        f"for that field. Create one: await store.create_index({collection!r}, {missing.group(1)!r}, "
                        f"{kind or 'keyword'!r}), pass indexes={{{missing.group(1)!r}: {kind or 'keyword'!r}}} to the knowledge base, "
                        "or keep auto_index=True.",
                        knowledge=collection or "",
                        store=self.name,
                        raw_error=exc,
                    ) from exc

                if _is_transient(exc) and attempt < self.retries:
                    await asyncio.sleep(min(0.5 * 2**attempt, 8.0))
                    attempt += 1
                    continue

                raise self._error(operation, exc) from exc

    async def version(self) -> tuple[int, int]:
        """The Qdrant server's ``(major, minor)`` version (local mode reports the client's)."""
        if self._server_version is None:
            info = await self._call("info", self.client.info)
            self._server_version = _version(getattr(info, "version", None))

        return self._server_version

    async def health(self) -> dict[str, Any]:
        """Check the connection: the server's version and how many collections it holds. Raises
        ``StorageConnectionError`` when Qdrant cannot be reached or refuses the key."""
        info = await self._call("info", self.client.info)
        collections = await self.list_collections()

        return {"store": self.name, "url": self.url or "local", "version": getattr(info, "version", None), "collections": len(collections)}

    # -------------------------------------------------------------- filters
    def _condition(self, node: Filter, prefix: str) -> Any:
        m = self._models

        if isinstance(node, And):
            return m.Filter(must=[self._condition(item, prefix) for item in node.items])

        if isinstance(node, Or):
            return m.Filter(should=[self._condition(item, prefix) for item in node.items])

        if isinstance(node, Not):
            return m.Filter(must_not=[self._condition(node.item, prefix)])

        return self._compare(Compare(prefix + node.field, node.op, node.value))

    def _equal(self, field: str, value: Scalar) -> Any:
        m = self._models

        if isinstance(value, bool | str):
            return m.FieldCondition(key=field, match=m.MatchValue(value=value))

        return m.FieldCondition(key=field, range=m.Range(gte=float(value), lte=float(value)))  # int and float compare equal

    def _any(self, field: str, values: Sequence[Scalar]) -> Any:
        """A record whose ``field`` equals one of ``values``: one ``MatchAny`` for the strings, one condition each for
        the rest (numbers compare by value, so 1 and 1.0 are equal)."""
        m = self._models
        strings = [v for v in values if isinstance(v, str)]
        parts = [self._equal(field, v) for v in values if not isinstance(v, str)]

        if strings:
            parts.insert(0, m.FieldCondition(key=field, match=m.MatchAny(any=strings)))

        return parts[0] if len(parts) == 1 else m.Filter(should=parts)

    def _compare(self, node: Compare) -> Any:
        m = self._models

        if node.op == "eq":
            return self._equal(node.field, node.value)  # type: ignore[arg-type]

        if node.op == "ne":
            return m.Filter(must_not=[self._equal(node.field, node.value)])  # type: ignore[arg-type]

        if node.op in ("in", "nin"):
            either = self._any(node.field, node.value)  # type: ignore[arg-type]

            return either if node.op == "in" else m.Filter(must_not=[either])

        return m.FieldCondition(key=node.field, range=m.Range(**{node.op: float(node.value)}))  # type: ignore[arg-type]

    def _filter(self, node: Filter | None, prefix: str, ids: Sequence[str] | None = None) -> Any:
        m = self._models
        must: list[Any] = []

        if ids is not None:
            must.append(m.HasIdCondition(has_id=[_point_id(i) for i in ids]))

        if node is not None:
            must.append(self._condition(node, prefix))

        return m.Filter(must=must) if must else None

    # -------------------------------------------------------------- collections
    async def _load(self, name: str) -> _Collection | None:
        """The collection's settings from Qdrant (one request), or ``None`` if there is none."""
        try:
            details = await self._call("get_collection", lambda: self.client.get_collection(name))
        except StorageError as exc:
            if exc.raw_error is not None and _is_not_found(exc.raw_error):
                return None

            raise

        params = details.config.params.vectors

        if isinstance(params, dict):  # named dense vectors: Orqestra uses the unnamed one
            params = params.get("") or next(iter(params.values()))

        distance = {"Cosine": "cosine", "Dot": "dot", "Euclid": "euclidean"}.get(getattr(params.distance, "value", str(params.distance)), "cosine")
        metadata = {str(k): str(v) for k, v in (getattr(details.config, "metadata", None) or {}).items()}
        mode = metadata.pop(_MODE, None)
        layout = metadata.pop(_LAYOUT, None)
        schema = dict(getattr(details, "payload_schema", None) or {})

        # An earlier version recorded the keyword mode but no layout: its payloads are flat. A collection with neither
        # was made outside Orqestra and is taken as nested, which is what LangChain writes.
        nested = layout == "nested" or (mode is None and _FLAT_TEXT not in schema)

        if mode is None:  # made outside Orqestra, or by an older version: work out what it has
            sparse = getattr(details.config.params, "sparse_vectors", None) or {}
            mode = "sparse" if _SPARSE in sparse else "text" if _TEXT in schema or _FLAT_TEXT in schema else "none"

        found = _Collection(CollectionInfo(name, int(params.size), distance, metadata), mode, set(schema), nested)  # type: ignore[arg-type]
        self._collections[name] = found

        return found

    async def _require(self, name: str) -> _Collection:
        found = self._collections.get(name) or await self._load(name)

        if found is None:
            raise KnowledgeError(f"There is no collection named '{name}' in Qdrant.", knowledge=name, store=self.name)

        return found

    async def _keyword_mode(self) -> str:
        if self.keyword is None:
            return "none"

        if self.keyword != "auto":
            return self.keyword

        return "text" if self._local or await self.version() >= _TEXT_QUERY_SINCE else "sparse"

    async def create_collection(
        self, name: str, *, dimension: int, metric: Metric = "cosine", metadata: Mapping[str, str] | None = None
    ) -> CollectionInfo:
        """Create the collection, or return it when it exists with the same dimension and metric.

        Args:
            name: The collection's name.
            dimension: The length of every vector.
            metric: ``"cosine"``, ``"dot"`` or ``"euclidean"``.
            metadata: Settings to record with it, such as the embedding model's name.

        Returns:
            The collection's settings.

        Raises:
            EmbeddingMismatchError: It exists with another dimension or metric.
            KnowledgeError: The store does not support the metric.
        """
        check_collection_name(name)
        check_metric(metric, self)
        existing = await self._load(name)

        if existing is None:
            existing = await self._create(name, dimension, metric, metadata)

        info = existing.info

        if (info.dimension, info.metric) != (dimension, metric):
            raise EmbeddingMismatchError(
                expected=f"{info.dimension} dimensions, {info.metric}",
                actual=f"{dimension} dimensions, {metric}",
                knowledge=name,
                store=self.name,
            )

        return info

    async def _create(self, name: str, dimension: int, metric: Metric, metadata: Mapping[str, str] | None) -> _Collection:
        m = self._models
        mode = await self._keyword_mode()
        distance = {"cosine": m.Distance.COSINE, "dot": m.Distance.DOT, "euclidean": m.Distance.EUCLID}[metric]
        sparse = {_SPARSE: m.SparseVectorParams(modifier=m.Modifier.IDF)} if mode == "sparse" else None

        if mode == "text" and not self._local and await self.version() < _TEXT_QUERY_SINCE:
            raise KnowledgeError(
                f"keyword='text' needs Qdrant 1.20 or later; this server is {'.'.join(map(str, await self.version()))}. Use keyword='sparse' or 'auto'.",
                knowledge=name,
                store=self.name,
            )

        try:
            await self._call(
                "create_collection",
                lambda: self.client.create_collection(
                    name, vectors_config=m.VectorParams(size=dimension, distance=distance, on_disk=self.on_disk or None), sparse_vectors_config=sparse
                ),
            )
        except StorageError as exc:
            if "already exists" not in str(exc).lower():
                raise

            created = await self._load(name)  # another process made it at the same moment

            if created is None:
                raise

            return created

        try:
            await self._call("update_collection", lambda: self.client.update_collection(name, metadata={**dict(metadata or {}), _MODE: mode, _LAYOUT: "nested"}))

            if mode == "text":
                await self._call(
                    "create_payload_index",
                    lambda: self._index_call(name, _TEXT, m.TextIndexParams(type=m.TextIndexType.TEXT, scoring=m.TextScoringParams(type=m.TextScoringType.BM25))),
                )
        except StorageError as exc:
            await self._call("delete_collection", lambda: self.client.delete_collection(name))
            raise StorageError(
                f"Qdrant made collection '{name}' but could not finish setting it up, so it was removed again: {exc}. "
                "Orqestra keeps the embedding model's name in collection metadata, which needs a recent Qdrant; "
                "upgrade the server (Qdrant Cloud and the current qdrant/qdrant Docker image have it).",
                backend=self.name,
                operation="create_collection",
                raw_error=exc,
            ) from exc

        found = _Collection(CollectionInfo(name, dimension, metric, dict(metadata or {})), mode, {_TEXT} if mode == "text" else set(), True)
        self._collections[name] = found

        return found

    def _index_call(self, collection: str, field: str, schema: Any) -> Awaitable[Any]:
        with warnings.catch_warnings():  # local mode warns that indexes do nothing there; that is expected
            warnings.simplefilter("ignore", UserWarning)

            return self.client.create_payload_index(collection, field, field_schema=schema, wait=True)  # type: ignore[no-any-return]

    async def create_index(self, collection: str, field: str, kind: IndexKind, *, tenant: bool = False) -> None:
        """Index ``field`` for filtering (``"keyword"``, ``"integer"``, ``"float"`` or ``"bool"``). ``tenant=True``
        (keyword only) tells Qdrant the field separates tenants. Nothing happens if the field is indexed already, or
        in local mode, where indexes have no effect."""
        if kind not in INDEX_KINDS:
            raise ValueError(f"kind must be one of {sorted(INDEX_KINDS)}, not {kind!r}.")

        if tenant and kind != "keyword":
            raise ValueError("Only a keyword index can mark the tenant field.")

        found = await self._require(collection)

        path = found.prefix + field

        if path in found.indexed or self._local:
            return

        m = self._models
        schema = {
            "keyword": m.KeywordIndexParams(type=m.KeywordIndexType.KEYWORD, is_tenant=tenant or None),
            "integer": m.IntegerIndexParams(type=m.IntegerIndexType.INTEGER),
            "float": m.FloatIndexParams(type=m.FloatIndexType.FLOAT),
            "bool": m.BoolIndexParams(type=m.BoolIndexType.BOOL),
        }[kind]
        await self._call("create_payload_index", lambda: self._index_call(collection, path, schema))
        found.indexed.add(path)

    async def get_collection(self, name: str) -> CollectionInfo | None:
        """The collection's settings.

        Args:
            name: The collection's name.

        Returns:
            The settings, or None when there is no such collection.
        """
        found = await self._load(name)

        return found.info if found is not None else None

    async def list_collections(self) -> list[str]:
        """The names of the collections in this store."""
        result = await self._call("get_collections", self.client.get_collections)

        return sorted(c.name for c in result.collections)

    async def drop_collection(self, name: str) -> None:
        """Delete the collection and everything in it. Nothing happens if it does not exist.

        Args:
            name: The collection's name.
        """
        self._collections.pop(name, None)

        if await self._call("collection_exists", lambda: self.client.collection_exists(name)):
            await self._call("delete_collection", lambda: self.client.delete_collection(name))

    # -------------------------------------------------------------- records
    @staticmethod
    def _record(point: Any, include_vectors: bool, found: _Collection) -> VectorRecord:
        payload = dict(point.payload or {})
        text = str(payload.pop(found.text_key, ""))

        if found.nested:
            payload = dict(payload.get(_META) or {})

        record_id = str(payload.pop(_ID, point.id))
        vector = point.vector if include_vectors else None

        if isinstance(vector, dict):  # the dense vector is the unnamed one; the sparse one is Orqestra's own
            vector = vector.get("")

        return VectorRecord(record_id, tuple(vector) if vector is not None else None, text, payload)

    def _point(self, record: VectorRecord, found: _Collection) -> Any:
        m = self._models
        dense = [float(x) for x in record.vector or ()]
        vector: Any = dense

        if found.mode == "sparse":
            indices, values = sparse_document(record.text, avg_len=self.bm25_avg_len)
            vector = {"": dense, _SPARSE: m.SparseVector(indices=indices, values=values)} if indices else {"": dense}

        metadata = {**dict(record.metadata), _ID: record.id}
        payload = {_TEXT: record.text, _META: metadata} if found.nested else {**metadata, _FLAT_TEXT: record.text}

        return m.PointStruct(id=_point_id(record.id), vector=vector, payload=payload)

    async def upsert(self, collection: str, records: Sequence[VectorRecord]) -> None:
        """Insert or replace records by id.

        Args:
            collection: The collection's name.
            records: Records whose vectors have the collection's dimension.

        Raises:
            KnowledgeError: The collection does not exist, or a record has no id or a vector of the wrong size.
        """
        if not records:
            return

        found = await self._require(collection)
        check_records(found.info, records, store=self.name)

        for offset in range(0, len(records), _PAGE):
            points = [self._point(r, found) for r in records[offset : offset + _PAGE]]
            await self._call("upsert", functools.partial(self.client.upsert, collection, points=points, wait=True), collection=collection)

    async def search(
        self,
        collection: str,
        vector: Sequence[float],
        *,
        k: int,
        filter: Filter | None = None,
        include_vectors: bool = False,
    ) -> list[Match]:
        """The ``k`` records nearest to ``vector`` that pass ``filter``, best first.

        Args:
            collection: The collection's name.
            vector: The query vector.
            k: The most results.
            filter: A filter built with ``F``.
            include_vectors: Also return each record's vector.

        Returns:
            The matches, higher scores first.

        Raises:
            KnowledgeError: The collection does not exist or the vector has the wrong size.
            UnsupportedFilterError: The store cannot run the filter.
        """
        check_k(k)
        check_filter(self, filter)
        found = await self._require(collection)
        info = found.info

        if len(vector) != info.dimension:
            raise KnowledgeError(f"The query vector has {len(vector)} numbers; '{collection}' holds {info.dimension}.", knowledge=collection, store=self.name)

        query = self._filter(filter, found.prefix)
        result = await self._call(
            "query_points",
            lambda: self.client.query_points(
                collection,
                query=[float(x) for x in vector],
                query_filter=query,
                limit=k,
                with_payload=True,
                with_vectors=[""] if include_vectors and found.mode == "sparse" else include_vectors,
            ),
            collection=collection,
        )
        sign = -1.0 if info.metric == "euclidean" else 1.0  # Qdrant reports the distance for Euclid; higher must be better

        return [Match(self._record(point, include_vectors, found), sign * float(point.score)) for point in result.points]

    async def keyword_search(self, collection: str, text: str, *, k: int, filter: Filter | None = None) -> list[Match]:
        """The ``k`` records that best match the words of ``text``, best first.

        Args:
            collection: The collection's name.
            text: The search words.
            k: The most results.
            filter: A filter built with ``F``.

        Returns:
            The matches.

        Raises:
            KnowledgeError: The collection does not exist, or this store does not rank keywords.
            UnsupportedFilterError: The store cannot run the filter.
        """
        check_k(k)
        check_filter(self, filter)
        found = await self._require(collection)
        m = self._models

        if found.mode == "none":
            raise KnowledgeError(
                f"Collection '{collection}' has no keyword ranking in Qdrant (it was created with keyword=None, or outside "
                "Orqestra). Give the knowledge base keyword_index=SQLiteStore('keywords.db'), or recreate the collection.",
                knowledge=collection,
                store=self.name,
            )

        if found.mode == "sparse":
            indices, values = sparse_query(text)

            if not indices:
                return []

            query: Any = m.SparseVector(indices=indices, values=values)
            using = _SPARSE
        else:
            if not text.strip():
                return []

            query = m.TextQuery(text=m.TextQueryInput(query=text))
            using = found.text_key

        condition = self._filter(filter, found.prefix)
        result = await self._call(
            "query_points",
            lambda: self.client.query_points(collection, query=query, using=using, query_filter=condition, limit=k, with_payload=True),
            collection=collection,
        )

        return [Match(self._record(point, False, found), float(point.score)) for point in result.points if point.score > 0]

    async def get(
        self,
        collection: str,
        ids: Sequence[str] | None = None,
        *,
        filter: Filter | None = None,
        limit: int | None = None,
        include_vectors: bool = False,
    ) -> list[VectorRecord]:
        """Read records by id, or every record that passes a filter.

        Args:
            collection: The collection's name.
            ids: The ids wanted. Missing ids are skipped.
            filter: A filter built with ``F``.
            limit: The most records to return.
            include_vectors: Also return each record's vector.

        Returns:
            The records.
        """
        check_filter(self, filter)
        found = await self._require(collection)

        if ids is not None and not ids:
            return []

        records: list[VectorRecord] = []
        offset: Any = None
        query = self._filter(filter, found.prefix, ids)
        vectors: Any = [""] if include_vectors and found.mode == "sparse" else include_vectors

        while limit is None or len(records) < limit:
            page = _PAGE if limit is None else min(_PAGE, limit - len(records))
            points, offset = await self._call(
                "scroll",
                functools.partial(
                    self.client.scroll, collection, scroll_filter=query, limit=page, offset=offset, with_payload=True, with_vectors=vectors
                ),
                collection=collection,
            )
            records.extend(self._record(p, include_vectors, found) for p in points)

            if offset is None:
                break

        return sorted(records, key=lambda r: r.id)

    async def delete(self, collection: str, ids: Sequence[str] | None = None, *, filter: Filter | None = None) -> None:
        """Delete records by id or by filter. When both are given, only listed ids that pass the filter are deleted.

        Args:
            collection: The collection's name.
            ids: The ids to delete.
            filter: Delete what passes this filter.

        Raises:
            ValueError: Neither ``ids`` nor ``filter`` was given.
        """
        if ids is None and filter is None:
            raise ValueError("delete() needs ids or a filter; to remove everything, drop the collection.")

        check_filter(self, filter)
        found = await self._require(collection)
        m = self._models

        if filter is None:
            if not ids:
                return

            selector = m.PointIdsList(points=[_point_id(i) for i in ids])
        else:
            if ids is not None and not ids:
                return

            selector = m.FilterSelector(filter=self._filter(filter, found.prefix, ids))

        await self._call("delete", lambda: self.client.delete(collection, points_selector=selector, wait=True), collection=collection)

    async def count(self, collection: str, *, filter: Filter | None = None) -> int:
        """Count records.

        Args:
            collection: The collection's name.
            filter: Count only what passes this filter.

        Returns:
            The number of records.
        """
        check_filter(self, filter)
        found = await self._require(collection)
        query = self._filter(filter, found.prefix)
        result = await self._call("count", lambda: self.client.count(collection, count_filter=query, exact=True), collection=collection)

        return int(result.count)

    @property
    def sync_client(self) -> Any:
        """Qdrant's own synchronous ``QdrantClient``, connected to the same server with the same key and timeout.

        For what Orqestra's interface does not cover, in Qdrant's own words::

            info = store.sync_client.get_collection("products")
            print(info.status, info.points_count, info.payload_schema)
            points, _ = store.sync_client.scroll("products", limit=3, with_payload=True)

        ``store.client`` is the asynchronous client (``await store.client.get_collection(...)``). In local mode (a
        folder or memory) only that one exists: a second client cannot open the same folder, and a second in-memory
        client would be a different, empty database.
        """
        if self._connection is None:
            raise KnowledgeError(
                "sync_client is only available for a store that connects to a Qdrant server (url= or host=). "
                "In local mode, or with a client you passed in, use the asynchronous client: await store.client.get_collection(...)."
            )

        if self._sync_client is None:
            from qdrant_client import QdrantClient

            self._sync_client = QdrantClient(**self._connection)

        return self._sync_client

    async def close(self) -> None:
        """Release connections and files. Safe to call twice."""
        for client, closing in ((self.client, True), (self._sync_client, False)):
            if client is None:
                continue
            try:
                if closing:
                    await client.close()
                else:
                    client.close()
            except Exception:  # noqa: BLE001, S110 - closing twice or a client that is already gone
                pass
        self._sync_client = None

    def __repr__(self) -> str:
        return f"QdrantStore(url={self.url!r}, keyword={self.keyword!r})" if self.url else f"QdrantStore(local, keyword={self.keyword!r})"
