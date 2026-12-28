"""``ChromaStore``: Chroma as a vector store. ``pip install "orqestra[chroma]"``.

    ChromaStore(path="./chroma-data")                              # saved in a folder, no server
    ChromaStore(host="localhost", port=8000)                       # a Chroma server (`chroma run`, or Docker: chromadb/chroma)
    ChromaStore(host="chroma.example.com", ssl=True, headers={"Authorization": "Bearer ..."})   # a server with a token
    ChromaStore.cloud(api_key=..., database="shop")                # Chroma Cloud (or CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE)
    ChromaStore(client=chromadb.HttpClient(...))                   # any client you built
    ChromaStore()                                                  # in memory, for tests

What it uses of Chroma:

* **Dense search** with HNSW and metadata filters.
* **Tenants and databases**: Chroma's own isolation above collections. ``tenant=`` and ``database=`` choose them;
  ``create_database=True`` creates a missing database on a server or local folder (Chroma Cloud databases are made in
  its dashboard). A knowledge base's ``tenant_key`` still separates customers inside one collection.
* **Filters**: every operator except ``not`` (Chroma has no negation that keeps the rule that a record without the
  field matches ``!=``). Write ``!=`` and ``not_in`` directly; a filter with ``~`` is refused before any call.
* **Keyword ranking**: Chroma ranks by words (BM25 on sparse vectors, through its Search API) only on Chroma Cloud and
  distributed Chroma; a single-node server or local folder refuses sparse indexes ("Sparse vector indexing is not
  enabled in local", checked with chromadb 1.5.9). So by default this store has no keyword ranking and a knowledge
  base keeps its own keyword index. ``keyword="native"`` uses Chroma's: Orqestra writes each chunk's BM25 term
  weights as a sparse vector and Chroma applies the inverse document frequency (``bm25=True``). **Not yet tested
  against Chroma Cloud.**
* **Chroma Cloud's limits are checked before any call** (as published on 2026-12-27 at
  https://docs.trychroma.com/cloud/quotas-limits): at most 300 records per write (larger writes are split), 300
  results per query, 8 conditions per filter, 16,384 bytes per document and 32 metadata keys per record. A local or
  self-hosted server's own batch limit is read from it.
* **Retries**: a refused connection, a timeout or a rate limit is retried with backoff (``retries=``).
* Chroma's upsert merges metadata into the old record's; this store replaces it, like every other store.
* Chroma's client is synchronous; each call runs in a worker thread so it does not block the event loop. The client
  is made on first use, so creating the store never waits on the network.
"""

from __future__ import annotations

import asyncio
import math
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, TypeVar

from orqestra.core.errors import (
    EmbeddingMismatchError,
    KnowledgeError,
    ProviderNotInstalledError,
    StorageConnectionError,
    StorageError,
    UnsupportedFilterError,
)
from orqestra.knowledge.filters import ALL_OPERATORS, And, Compare, Filter, Not, Or
from orqestra.knowledge.keyword import sparse_document, sparse_query
from orqestra.knowledge.stores.base import (
    CollectionInfo,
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

__all__ = ["ChromaStore"]

T = TypeVar("T")
_DIMENSION = "oq_dimension"
_METRIC = "oq_metric"
_KEYWORD = "oq_keyword"
_SPARSE = "oq_bm25"
_SPACE = {"cosine": "cosine", "dot": "ip", "euclidean": "l2"}
_OPS = {"eq": "$eq", "ne": "$ne", "gt": "$gt", "gte": "$gte", "lt": "$lt", "lte": "$lte", "in": "$in", "nin": "$nin"}
_LOCAL_PAGE = 1000


class _Limits:
    """What a Chroma deployment accepts per request (``None``: no limit Orqestra knows of)."""

    __slots__ = ("document_bytes", "metadata_keys", "predicates", "results", "write")

    def __init__(self, write: int, results: int | None = None, predicates: int | None = None, document_bytes: int | None = None, metadata_keys: int | None = None) -> None:
        self.write = write
        self.results = results
        self.predicates = predicates
        self.document_bytes = document_bytes
        self.metadata_keys = metadata_keys


#: Chroma Cloud's published quotas (https://docs.trychroma.com/cloud/quotas-limits, read 2026-12-27).
CLOUD_LIMITS = _Limits(write=300, results=300, predicates=8, document_bytes=16_384, metadata_keys=32)


def _chromadb() -> Any:
    try:
        import chromadb
    except ImportError as exc:
        raise ProviderNotInstalledError(
            "The Chroma store needs the chromadb package. Install it with: pip install \"orqestra[chroma]\"",
            provider="chroma",
            package="chromadb",
        ) from exc

    return chromadb


def _where(node: Filter | None) -> dict[str, Any] | None:
    """``node`` as a Chroma ``where`` (Chroma refuses ``{}`` and ``$and`` with one item, so neither is produced)."""
    if node is None:
        return None

    if isinstance(node, Not):
        raise UnsupportedFilterError("The chroma store cannot run filters with not.", store="chroma")

    if isinstance(node, And | Or):
        items = [_where(item) for item in node.items]

        return items[0] if len(items) == 1 else {"$and" if isinstance(node, And) else "$or": items}

    assert isinstance(node, Compare)

    if isinstance(node.value, tuple):
        kinds = {"bool" if isinstance(v, bool) else "str" if isinstance(v, str) else "number" for v in node.value}

        if len(kinds) > 1:  # Chroma refuses a list of mixed types: spell it out as equalities
            if node.op == "in":
                return {"$or": [{node.field: {"$eq": v}} for v in node.value]}

            return {"$and": [{node.field: {"$ne": v}} for v in node.value]}

        return {node.field: {_OPS[node.op]: list(node.value)}}

    return {node.field: {_OPS[node.op]: node.value}}


def _predicates(where: Mapping[str, Any] | None) -> int:
    """How many conditions a ``where`` holds (what Chroma Cloud counts against its limit)."""
    if not where:
        return 0

    total = 0

    for key, value in where.items():
        total += sum(_predicates(item) for item in value) if key in ("$and", "$or") else 1

    return total


def _is_transient(exc: BaseException) -> bool:
    kind = type(exc).__name__

    if "could not connect to a chroma server" in str(exc).lower():
        return True

    return isinstance(exc, ConnectionError | TimeoutError) or kind in {"RateLimitError", "ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout", "RemoteProtocolError"} or "Timeout" in kind


def _is_not_found(exc: BaseException) -> bool:
    text = str(exc).lower()

    return type(exc).__name__ == "NotFoundError" or "does not exist" in text or "not found" in text


class ChromaStore:
    """A vector store on Chroma.

    Args:
        path: A folder to save to. Leave out (with ``host``) for an in-memory store.
        host: A Chroma server's host name.
        port: The server's port.
        ssl: Use HTTPS to the server.
        headers: Extra HTTP headers for the server (an ``Authorization`` or ``X-Chroma-Token`` token).
        tenant: The Chroma tenant (Chroma's default tenant when left out; Chroma Cloud finds it from the API key).
        database: The Chroma database (Chroma's default database when left out).
        create_database: Create ``database`` (and ``tenant``) if missing, on a server or local folder.
        client: A Chroma client you built yourself; connection options are then ignored.
        keyword: ``"native"`` to rank keywords with Chroma's BM25 (Chroma Cloud or distributed Chroma only), or
            ``None`` (default) to leave keyword ranking to the knowledge base.
        retries: Extra attempts after a connection failure, a timeout or a rate limit.
        cloud_limits: Apply Chroma Cloud's limits (set automatically by ``ChromaStore.cloud``).
    """

    name = "chroma"

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        host: str | None = None,
        port: int = 8000,
        ssl: bool = False,
        headers: Mapping[str, str] | None = None,
        tenant: str | None = None,
        database: str | None = None,
        create_database: bool = False,
        client: Any = None,
        keyword: Literal["native"] | None = None,
        retries: int = 3,
        cloud_limits: bool = False,
        _make_client: Callable[[], Any] | None = None,
    ) -> None:
        """Set up the store. The client is made on first use. See the class documentation for the arguments."""
        chromadb = _chromadb()

        if keyword not in ("native", None):
            raise ValueError(f"keyword must be 'native' or None, not {keyword!r}.")

        if retries < 0:
            raise ValueError("retries must be 0 or more.")

        if client is None and _make_client is None:
            names = {"tenant": tenant or chromadb.DEFAULT_TENANT, "database": database or chromadb.DEFAULT_DATABASE}

            if host:
                _make_client = lambda: chromadb.HttpClient(host=host, port=port, ssl=ssl, headers=dict(headers or {}), **names)
            elif path is not None:
                folder = os.fspath(path)
                _make_client = lambda: chromadb.PersistentClient(path=folder, **names)
            else:
                _make_client = lambda: chromadb.EphemeralClient(**names)

        if client is not None and not cloud_limits:
            try:
                cloud_limits = "trychroma.com" in str(client.get_settings().chroma_server_host or "")
            except Exception:  # noqa: BLE001, S110 - a client without settings: not Chroma Cloud
                pass

        self._client_value = client
        self._make_client = _make_client
        self._server = {"host": host, "port": port, "ssl": ssl, "headers": dict(headers or {}), "path": os.fspath(path) if path is not None else None}
        self._lock = threading.Lock()
        self.host = host
        self.tenant = tenant
        self.database = database
        self.create_database = create_database
        self.keyword = keyword
        self.retries = retries
        self.where = "Chroma Cloud" if cloud_limits else f"{'https' if ssl else 'http'}://{host}:{port}" if host else os.fspath(path) if path is not None else "memory"
        self._limits: _Limits | None = CLOUD_LIMITS if cloud_limits else None
        self._sparse: dict[str, bool] = {}
        self.capabilities = StoreCapabilities(
            keyword=keyword == "native",
            persistent=bool(host) or path is not None or client is not None or cloud_limits,
            filters=ALL_OPERATORS - {"not"},
            max_batch=CLOUD_LIMITS.write if cloud_limits else _LOCAL_PAGE,
        )

    @classmethod
    def cloud(
        cls,
        api_key: str | None = None,
        *,
        tenant: str | None = None,
        database: str | None = None,
        keyword: Literal["native"] | None = "native",
        retries: int = 3,
        cloud_host: str = "api.trychroma.com",
    ) -> ChromaStore:
        """A store on Chroma Cloud. ``api_key``, ``tenant`` and ``database`` default to the ``CHROMA_API_KEY``,
        ``CHROMA_TENANT`` and ``CHROMA_DATABASE`` environment variables; Chroma finds the tenant (and the database,
        when the key has only one) from the key. Keyword ranking uses Chroma's own BM25 unless ``keyword=None``."""
        chromadb = _chromadb()
        key = api_key or os.environ.get("CHROMA_API_KEY")

        if not key:
            raise KnowledgeError("Chroma Cloud needs an API key: pass api_key= or set CHROMA_API_KEY.", store="chroma")

        def make() -> Any:
            return chromadb.CloudClient(tenant=tenant, database=database, api_key=key, cloud_host=cloud_host)

        return cls(tenant=tenant, database=database, keyword=keyword, retries=retries, cloud_limits=True, _make_client=make)

    # -------------------------------------------------------------- plumbing
    @property
    def client(self) -> Any:
        """The Chroma client (made on first use)."""
        with self._lock:
            if self._client_value is None:
                assert self._make_client is not None

                if self.create_database and self.database and self._limits is not CLOUD_LIMITS:
                    self._ensure_database()

                self._client_value = self._make_client()

            return self._client_value

    def _ensure_database(self) -> None:
        chromadb = _chromadb()
        server = self._server

        if server["host"]:
            settings = chromadb.Settings(
                chroma_api_impl="chromadb.api.fastapi.FastAPI",
                chroma_server_host=server["host"],
                chroma_server_http_port=server["port"],
                chroma_server_ssl_enabled=server["ssl"],
                chroma_server_headers=server["headers"] or None,
            )
        elif server["path"]:
            settings = chromadb.Settings(is_persistent=True, persist_directory=server["path"])
        else:
            settings = chromadb.Settings(is_persistent=False)

        admin = chromadb.AdminClient(settings)
        tenant = self.tenant or chromadb.DEFAULT_TENANT

        try:
            admin.get_tenant(tenant)
        except Exception:  # noqa: BLE001 - missing: create it
            admin.create_tenant(tenant)

        try:
            admin.get_database(self.database, tenant=tenant)
        except Exception:  # noqa: BLE001 - missing: create it
            admin.create_database(self.database, tenant=tenant)

    def _limits_of(self) -> _Limits:
        if self._limits is None:
            try:
                batch = int(self.client.get_max_batch_size())
            except Exception:  # noqa: BLE001 - older servers do not say
                batch = _LOCAL_PAGE

            self._limits = _Limits(write=max(1, min(batch, _LOCAL_PAGE)))

        return self._limits

    async def _run(self, operation: str, function: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        def call() -> T:
            attempt = 0

            while True:
                try:
                    return function(*args, **kwargs)
                except Exception as exc:
                    if _is_transient(exc) and attempt < self.retries:
                        time.sleep(min(0.5 * 2**attempt, 8.0))
                        attempt += 1
                        continue

                    raise

        try:
            return await asyncio.to_thread(call)
        except (KnowledgeError, StorageError):
            raise
        except Exception as exc:
            kind = type(exc).__name__

            if _is_transient(exc) or "Connect" in kind:
                raise StorageConnectionError(
                    f"Could not reach Chroma at {self.where} ({operation}, after {self.retries + 1} attempts): {kind}: {exc}".rstrip(": "),
                    backend=self.name,
                    operation=operation,
                    raw_error=exc,
                ) from exc

            if kind in {"ChromaAuthError", "AuthorizationError"} or "401" in str(exc) or "403" in str(exc):
                raise StorageConnectionError(
                    f"Chroma refused the credentials ({operation}): check the API key or token, the tenant and the database.",
                    backend=self.name,
                    operation=operation,
                    raw_error=exc,
                ) from exc

            text = str(exc)

            if ("Database" in text or "Tenant" in text) and "not found" in text.lower():
                raise KnowledgeError(
                    f"Chroma ({self.where}) has no such tenant or database: {text} Create it, or pass create_database=True "
                    "(on Chroma Cloud, create the database in the dashboard).",
                    store=self.name,
                    raw_error=exc,
                ) from exc

            if kind == "QuotaError":
                raise KnowledgeError(f"Chroma refused the request for a quota ({operation}): {exc}", store=self.name, raw_error=exc) from exc

            raise StorageError(f"Chroma failed ({operation}): {exc}", backend=self.name, operation=operation, raw_error=exc) from exc

    def _open(self, name: str) -> Any:
        self._limits_of()  # read the server's batch limit here, in the worker thread, not on the event loop

        try:
            return self.client.get_collection(name, embedding_function=None)
        except Exception as exc:
            if _is_not_found(exc):
                return None

            raise

    def _info_of(self, collection: Any) -> CollectionInfo:
        metadata = dict(collection.metadata or {})
        dimension = int(metadata.pop(_DIMENSION, 0))
        metric = str(metadata.pop(_METRIC, "cosine"))
        self._sparse[collection.name] = metadata.pop(_KEYWORD, None) == "native"

        return CollectionInfo(collection.name, dimension, metric, {str(k): str(v) for k, v in metadata.items()})  # type: ignore[arg-type]

    async def _collection(self, name: str) -> tuple[Any, CollectionInfo]:
        collection = await self._run("get_collection", self._open, name)

        if collection is None:
            raise KnowledgeError(f"There is no collection named '{name}' in Chroma ({self.where}).", knowledge=name, store=self.name)

        return collection, self._info_of(collection)

    async def health(self) -> dict[str, Any]:
        """Check the connection: Chroma's heartbeat, its version and how many collections the database holds. Raises
        ``StorageConnectionError`` when Chroma cannot be reached or refuses the credentials."""
        await self._run("heartbeat", lambda: self.client.heartbeat())
        version = await self._run("get_version", lambda: self.client.get_version())

        return {"store": self.name, "where": self.where, "version": version, "tenant": self.tenant, "database": self.database, "collections": len(await self.list_collections())}

    def _check_where(self, where: Mapping[str, Any] | None) -> None:
        limit = self._limits.predicates if self._limits is not None else None

        if limit is not None and _predicates(where) > limit:
            raise UnsupportedFilterError(
                f"Chroma Cloud allows at most {limit} conditions per filter; this one has {_predicates(where)} "
                "(a list of mixed types counts one per value). Simplify the filter.",
                store=self.name,
            )

    # -------------------------------------------------------------- collections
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
        existing = await self._run("get_collection", self._open, name)

        if existing is None:
            native = self.keyword == "native"
            stored = {**dict(metadata or {}), _DIMENSION: dimension, _METRIC: metric, **({_KEYWORD: "native"} if native else {})}
            options: dict[str, Any] = {"metadata": stored, "configuration": {"hnsw": {"space": _SPACE[metric]}}, "embedding_function": None}

            if native:  # Chroma refuses a configuration and a schema together: the metric goes in the schema
                chromadb = _chromadb()
                schema = chromadb.Schema()
                schema.create_index(config=chromadb.VectorIndexConfig(space=_SPACE[metric], embedding_function=None))
                schema.create_index(config=chromadb.SparseVectorIndexConfig(bm25=True), key=_SPARSE)
                options = {"metadata": stored, "schema": schema, "embedding_function": None}

            try:
                existing = await self._run("create_collection", lambda: self.client.create_collection(name, **options))
            except StorageError as exc:
                if native and "sparse" in str(exc).lower():
                    raise KnowledgeError(
                        f"This Chroma ({self.where}) cannot rank keywords itself: {exc}. Single-node Chroma has no sparse "
                        "indexes; use keyword=None and give the knowledge base keyword_index=SQLiteStore('keywords.db').",
                        knowledge=name,
                        store=self.name,
                        raw_error=exc,
                    ) from exc

                if "already exists" not in str(exc).lower():
                    raise

                existing = await self._run("get_collection", self._open, name)  # made by another process at the same moment

        info = self._info_of(existing)

        if (info.dimension, info.metric) != (dimension, metric):
            raise EmbeddingMismatchError(
                expected=f"{info.dimension} dimensions, {info.metric}",
                actual=f"{dimension} dimensions, {metric}",
                knowledge=name,
                store=self.name,
            )

        return info

    async def get_collection(self, name: str) -> CollectionInfo | None:
        """The collection's settings.

        Args:
            name: The collection's name.

        Returns:
            The settings, or None when there is no such collection.
        """
        collection = await self._run("get_collection", self._open, name)

        return self._info_of(collection) if collection is not None else None

    async def list_collections(self) -> list[str]:
        """The names of the collections in this store."""
        names: list[str] = []
        offset = 0

        while True:
            found = await self._run("list_collections", lambda offset=offset: self.client.list_collections(limit=100, offset=offset))
            names.extend(c if isinstance(c, str) else c.name for c in found)

            if len(found) < 100:
                return sorted(names)

            offset += 100

    async def drop_collection(self, name: str) -> None:
        """Delete the collection and everything in it. Nothing happens if it does not exist.

        Args:
            name: The collection's name.
        """
        if await self._run("get_collection", self._open, name) is not None:
            await self._run("delete_collection", lambda: self.client.delete_collection(name))

        self._sparse.pop(name, None)

    # -------------------------------------------------------------- records
    @staticmethod
    def _score(metric: str, distance: float) -> float:
        if metric == "euclidean":
            return -math.sqrt(max(distance, 0.0))  # Chroma reports the squared distance

        return 1.0 - distance  # cosine distance is 1 - similarity; inner-product distance is 1 - dot

    @staticmethod
    def _own(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
        return {k: v for k, v in (metadata or {}).items() if k != _SPARSE}

    def _check_write(self, collection: str, records: Sequence[VectorRecord], sparse: bool) -> None:
        limits = self._limits_of()

        for record in records:
            if limits.document_bytes is not None and len(record.text.encode("utf-8")) > limits.document_bytes:
                raise KnowledgeError(
                    f"Record {record.id!r} has {len(record.text.encode('utf-8'))} bytes of text; Chroma Cloud allows "
                    f"{limits.document_bytes}. Use a smaller chunk size (split.recursive(size=...)).",
                    knowledge=collection,
                    store=self.name,
                )

            keys = len(record.metadata) + int(sparse)

            if limits.metadata_keys is not None and keys > limits.metadata_keys:
                raise KnowledgeError(
                    f"Record {record.id!r} has {keys} metadata keys; Chroma Cloud allows {limits.metadata_keys} "
                    "(Orqestra uses up to 8 of its own). Keep fewer metadata fields.",
                    knowledge=collection,
                    store=self.name,
                )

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

        target, info = await self._collection(collection)
        check_records(info, records, store=self.name)
        sparse = self._sparse.get(collection, False)
        self._check_write(collection, records, sparse)
        page = self._limits_of().write

        for offset in range(0, len(records), page):
            batch = records[offset : offset + page]
            # Chroma's upsert merges metadata into the old record's; a key set to None is removed. Send None for every
            # old key the new record lacks, so the record is replaced, not merged.
            old = await self._run("get", lambda batch=batch: target.get(ids=[r.id for r in batch], include=["metadatas"]))
            previous = {i: dict(m or {}) for i, m in zip(old["ids"], old["metadatas"] or [None] * len(old["ids"]), strict=True)}
            metadatas: list[dict[str, Any] | None] = []

            for record in batch:
                merged: dict[str, Any] = {key: None for key in previous.get(record.id, {})}
                merged.update(record.metadata)

                if sparse:
                    merged[_SPARSE] = self._sparse_vector(*sparse_document(record.text))

                metadatas.append(merged or None)

            await self._run(
                "upsert",
                lambda batch=batch, metadatas=metadatas: target.upsert(
                    ids=[r.id for r in batch],
                    embeddings=[[float(x) for x in r.vector or ()] for r in batch],
                    documents=[r.text for r in batch],
                    metadatas=metadatas,
                ),
            )

    @staticmethod
    def _sparse_vector(indices: list[int], values: list[float]) -> Any:
        from chromadb.base_types import SparseVector

        return SparseVector(indices=indices, values=values)

    def _check_k(self, k: int) -> None:
        check_k(k)
        limit = self._limits.results if self._limits is not None else None

        if limit is not None and k > limit:
            raise KnowledgeError(f"Chroma Cloud returns at most {limit} results per query; asked for {k}.", store=self.name)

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
        self._check_k(k)
        check_filter(self, filter)
        where = _where(filter)
        self._check_where(where)
        target, info = await self._collection(collection)

        if len(vector) != info.dimension:
            raise KnowledgeError(f"The query vector has {len(vector)} numbers; '{collection}' holds {info.dimension}.", knowledge=collection, store=self.name)

        include = ["documents", "metadatas", "distances", *(["embeddings"] if include_vectors else [])]
        result = await self._run(
            "query",
            lambda: target.query(query_embeddings=[[float(x) for x in vector]], n_results=k, where=where, include=include),
        )
        ids = result["ids"][0]
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]
        embeddings = result["embeddings"][0] if include_vectors and result.get("embeddings") is not None else [None] * len(ids)
        matches = [
            Match(
                VectorRecord(i, tuple(float(x) for x in e) if e is not None else None, d or "", self._own(m)),
                self._score(info.metric, float(dist)),
            )
            for i, d, m, dist, e in zip(ids, documents, metadatas, distances, embeddings, strict=True)
        ]

        return sorted(matches, key=lambda match: (-match.score, match.record.id))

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
        self._check_k(k)
        check_filter(self, filter)
        where = _where(filter)
        self._check_where(where)
        target, _ = await self._collection(collection)

        if not self._sparse.get(collection, False):
            raise KnowledgeError(
                f"Collection '{collection}' has no keyword ranking in Chroma: single-node Chroma cannot rank keywords. "
                "Give the knowledge base keyword_index=SQLiteStore('keywords.db') (or use ChromaStore.cloud with keyword='native').",
                knowledge=collection,
                store=self.name,
            )

        indices, values = sparse_query(text)

        if not indices:
            return []

        chromadb = _chromadb()
        search = chromadb.Search()

        if where is not None:
            search = search.where(where)

        search = search.rank(chromadb.Knn(query=self._sparse_vector(indices, values), key=_SPARSE, limit=k)).limit(k)
        search = search.select(chromadb.K.DOCUMENT, chromadb.K.METADATA, chromadb.K.SCORE)
        result = await self._run("search", lambda: target.search(search))
        ids, documents, metadatas, scores = result["ids"][0], result["documents"][0], result["metadatas"][0], result["scores"][0]
        # Chroma ranks ascending (lower is better); Orqestra's scores are higher-is-better.
        matches = [
            Match(VectorRecord(i, None, d or "", self._own(m)), -float(s))
            for i, d, m, s in zip(ids, documents or [None] * len(ids), metadatas or [None] * len(ids), scores or [None] * len(ids), strict=True)
            if s is not None and -float(s) > 0
        ]

        return sorted(matches, key=lambda match: (-match.score, match.record.id))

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
        where = _where(filter)
        self._check_where(where)
        target, _ = await self._collection(collection)

        if ids is not None and not ids:
            return []

        include = ["documents", "metadatas", *(["embeddings"] if include_vectors else [])]
        page = self._limits_of().results or _LOCAL_PAGE
        records: list[VectorRecord] = []

        if ids is not None:  # by id: in pages of ids
            wanted = list(dict.fromkeys(ids))
            batches = [wanted[n : n + page] for n in range(0, len(wanted), page)]
            results = [await self._run("get", lambda b=b: target.get(ids=b, where=where, include=include)) for b in batches]
        else:  # by filter: in pages, up to limit
            results = []
            offset = 0

            while limit is None or offset < limit:
                size = page if limit is None else min(page, limit - offset)
                result = await self._run("get", lambda size=size, offset=offset: target.get(where=where, limit=size, offset=offset, include=include))
                results.append(result)
                offset += len(result["ids"])

                if len(result["ids"]) < size:
                    break

        for result in results:
            embeddings = result.get("embeddings") if include_vectors else None
            documents = result["documents"] or [""] * len(result["ids"])
            metadatas = result["metadatas"] or [None] * len(result["ids"])
            records.extend(
                VectorRecord(
                    result["ids"][n],
                    tuple(float(x) for x in embeddings[n]) if embeddings is not None else None,
                    documents[n] or "",
                    self._own(metadatas[n]),
                )
                for n in range(len(result["ids"]))
            )

        return sorted(records, key=lambda r: r.id)[: limit if limit is not None else None]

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
        where = _where(filter)
        self._check_where(where)
        target, _ = await self._collection(collection)

        if ids is not None and not ids:
            return

        if ids is None:
            await self._run("delete", lambda: target.delete(where=where))
            return

        page = self._limits_of().write

        for offset in range(0, len(ids), page):
            batch = list(ids[offset : offset + page])
            await self._run("delete", lambda batch=batch: target.delete(ids=batch, where=where))

    async def count(self, collection: str, *, filter: Filter | None = None) -> int:
        """Count records.

        Args:
            collection: The collection's name.
            filter: Count only what passes this filter.

        Returns:
            The number of records.
        """
        check_filter(self, filter)
        where = _where(filter)
        self._check_where(where)
        target, _ = await self._collection(collection)

        if filter is None:
            return int(await self._run("count", target.count))

        page = self._limits_of().results or _LOCAL_PAGE
        total = 0

        while True:
            result = await self._run("get", lambda offset=total: target.get(where=where, limit=page, offset=offset, include=[]))
            total += len(result["ids"])

            if len(result["ids"]) < page:
                return total

    async def close(self) -> None:
        """Release connections and files. Safe to call twice."""
        return None  # noqa: RET501  # Chroma's clients hold no connection that needs closing

    def __repr__(self) -> str:
        return f"ChromaStore({self.where}, keyword={self.keyword!r})"
