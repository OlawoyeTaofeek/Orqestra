"""``SQLiteStore``: a vector store in one local file, with nothing to install. The default for a knowledge base.

* Exact search: every vector that passes the filter is compared (numpy makes it fast when installed). Comfortable up
  to roughly a hundred thousand chunks on a laptop; beyond that, use Qdrant, Chroma or FAISS.
* Keyword search with BM25 through SQLite's full-text index (FTS5), so hybrid search needs nothing else. Words keep
  their diacritics: "ọjà" matches "Ọjà" but not "oja".
* Filters run inside SQLite, before any vector is read.
* Several processes may use the same file (SQLite locks it for each write).

    store = SQLiteStore("knowledge.db")
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from array import array
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from orqestra.core.errors import EmbeddingMismatchError, KnowledgeError, UnsupportedFilterError
from orqestra.knowledge.filters import And, Filter, Not, Or, Scalar
from orqestra.knowledge.keyword import tokens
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
    scores_many,
)
from orqestra.storage.sqlite import _Database

__all__ = ["SQLiteStore"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS oq_collections (
    name TEXT PRIMARY KEY,
    dimension INTEGER NOT NULL,
    metric TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS oq_records (
    collection TEXT NOT NULL,
    id TEXT NOT NULL,
    vector BLOB,
    text TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    UNIQUE (collection, id)
);
CREATE VIRTUAL TABLE IF NOT EXISTS oq_records_fts USING fts5(text, tokenize='unicode61 remove_diacritics 0');
"""
_FIELD = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_TYPES = {"str": "('text')", "bool": "('true','false')", "number": "('integer','real')"}


def _pack(vector: Sequence[float]) -> bytes:
    return array("f", vector).tobytes()


def _unpack(blob: bytes | None) -> tuple[float, ...] | None:
    if blob is None:
        return None

    values = array("f")
    values.frombytes(blob)

    return tuple(values)


def _kind(value: Scalar) -> str:
    if isinstance(value, bool):
        return "bool"

    return "str" if isinstance(value, str) else "number"


def _sql(node: Filter, params: list[Any]) -> str:
    """``node`` as a SQL expression on ``r.metadata`` that is always 0 or 1 (never NULL), so NOT is exact."""
    if isinstance(node, And):
        return "(" + " AND ".join(_sql(item, params) for item in node.items) + ")"

    if isinstance(node, Or):
        return "(" + " OR ".join(_sql(item, params) for item in node.items) + ")"

    if isinstance(node, Not):
        return f"(NOT {_sql(node.item, params)})"

    if not _FIELD.match(node.field):
        raise UnsupportedFilterError(f"Filter field {node.field!r} is not a valid metadata key.", store="sqlite")

    path = f'$."{node.field}"'

    def equal(value: Scalar) -> str:
        params.extend([path, path, int(value) if isinstance(value, bool) else value])

        return f"COALESCE((json_type(r.metadata, ?) IN {_TYPES[_kind(value)]} AND json_extract(r.metadata, ?) = ?), 0)"

    if node.op in ("eq", "ne"):
        expression = equal(node.value)  # type: ignore[arg-type]

        return expression if node.op == "eq" else f"(NOT {expression})"

    if node.op in ("in", "nin"):
        expression = "(" + " OR ".join(equal(v) for v in node.value) + ")"  # type: ignore[union-attr]

        return expression if node.op == "in" else f"(NOT {expression})"

    operator = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}[node.op]
    params.extend([path, path, node.value])

    return f"COALESCE((json_type(r.metadata, ?) IN ('integer','real') AND json_extract(r.metadata, ?) {operator} ?), 0)"


def _where(collection: str, node: Filter | None) -> tuple[str, list[Any]]:
    params: list[Any] = [collection]
    clause = "r.collection = ?"

    if node is not None:
        clause += " AND " + _sql(node, params)

    return clause, params


class SQLiteStore:
    """A vector store in one local SQLite file, with nothing to install. It is a knowledge base's default store.

    Search is exact and comfortable up to roughly a hundred thousand chunks on a laptop. Keyword search uses
    SQLite's full-text index, so hybrid search works with nothing else. Several processes may share the file.

    Args:
        path: The database file, created with its folder if missing. Use ``MemoryStore`` for data that should not
            be saved.
        timeout: Seconds to wait for another process's write to finish.

    Example:
        ```python
        from orqestra.knowledge import KnowledgeBase
        from orqestra.knowledge.stores import SQLiteStore

        store = SQLiteStore("data/knowledge.db")
        kb = KnowledgeBase("shop-docs", embedder="openai:text-embedding-3-small", store=store)
        ```
    """

    name = "sqlite"
    capabilities = StoreCapabilities(keyword=True, persistent=True)

    def __init__(self, path: str | os.PathLike[str] = ".orqestra/knowledge.db", *, timeout: float = 30.0) -> None:
        """Open the database file, creating it if needed. See the class documentation."""
        target = Path(path)

        if str(path) not in (":memory:",) and not str(path).startswith("file::memory:"):
            target.parent.mkdir(parents=True, exist_ok=True)

        self.path = str(target)
        self._db = _Database(path, timeout=timeout, schema=_SCHEMA)

    # -------------------------------------------------------------- collections
    def _info(self, name: str) -> CollectionInfo | None:
        rows = self._db.read("SELECT dimension, metric, metadata FROM oq_collections WHERE name = ?", (name,))

        if not rows:
            return None

        dimension, metric, metadata = rows[0]

        return CollectionInfo(name, int(dimension), metric, json.loads(metadata))

    def _require(self, name: str) -> CollectionInfo:
        info = self._info(name)

        if info is None:
            raise KnowledgeError(f"There is no collection named '{name}' in {self.path}.", knowledge=name, store=self.name)

        return info

    def _create(self, name: str, dimension: int, metric: Metric, metadata: Mapping[str, str] | None) -> CollectionInfo:
        with self._db.transaction("create collection") as connection:
            rows = connection.execute("SELECT dimension, metric, metadata FROM oq_collections WHERE name = ?", (name,)).fetchall()

            if rows:
                existing = CollectionInfo(name, int(rows[0][0]), rows[0][1], json.loads(rows[0][2]))

                if (existing.dimension, existing.metric) != (dimension, metric):
                    raise EmbeddingMismatchError(
                        expected=f"{existing.dimension} dimensions, {existing.metric}",
                        actual=f"{dimension} dimensions, {metric}",
                        knowledge=name,
                        store=self.name,
                    )

                return existing

            connection.execute(
                "INSERT INTO oq_collections (name, dimension, metric, metadata) VALUES (?, ?, ?, ?)",
                (name, dimension, metric, json.dumps(dict(metadata or {}))),
            )

        return CollectionInfo(name, dimension, metric, dict(metadata or {}))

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

        return await asyncio.to_thread(self._create, name, dimension, metric, metadata)

    async def get_collection(self, name: str) -> CollectionInfo | None:
        """The collection's settings.

        Args:
            name: The collection's name.

        Returns:
            The settings, or None when there is no such collection.
        """
        return await asyncio.to_thread(self._info, name)

    async def list_collections(self) -> list[str]:
        """The names of the collections in this store."""
        rows = await asyncio.to_thread(self._db.read, "SELECT name FROM oq_collections ORDER BY name")

        return [row[0] for row in rows]

    def _drop(self, name: str) -> None:
        with self._db.transaction("drop collection") as connection:
            connection.execute("DELETE FROM oq_records_fts WHERE rowid IN (SELECT rowid FROM oq_records WHERE collection = ?)", (name,))
            connection.execute("DELETE FROM oq_records WHERE collection = ?", (name,))
            connection.execute("DELETE FROM oq_collections WHERE name = ?", (name,))

    async def drop_collection(self, name: str) -> None:
        """Delete the collection and everything in it. Nothing happens if it does not exist.

        Args:
            name: The collection's name.
        """
        await asyncio.to_thread(self._drop, name)

    # -------------------------------------------------------------- records
    def _upsert(self, collection: str, records: Sequence[VectorRecord]) -> None:
        info = self._require(collection)
        check_records(info, records, store=self.name)

        with self._db.transaction("upsert") as connection:
            for record in records:
                metadata = json.dumps(dict(record.metadata), ensure_ascii=False)
                row = connection.execute("SELECT rowid FROM oq_records WHERE collection = ? AND id = ?", (collection, record.id)).fetchone()

                if row is None:
                    cursor = connection.execute(
                        "INSERT INTO oq_records (collection, id, vector, text, metadata) VALUES (?, ?, ?, ?, ?)",
                        (collection, record.id, _pack(record.vector or ()), record.text, metadata),
                    )
                    rowid = cursor.lastrowid
                else:
                    rowid = row[0]
                    connection.execute(
                        "UPDATE oq_records SET vector = ?, text = ?, metadata = ? WHERE rowid = ?",
                        (_pack(record.vector or ()), record.text, metadata, rowid),
                    )
                    connection.execute("DELETE FROM oq_records_fts WHERE rowid = ?", (rowid,))

                connection.execute("INSERT INTO oq_records_fts (rowid, text) VALUES (?, ?)", (rowid, record.text))

    async def upsert(self, collection: str, records: Sequence[VectorRecord]) -> None:
        """Insert or replace records by id.

        Args:
            collection: The collection's name.
            records: Records whose vectors have the collection's dimension.

        Raises:
            KnowledgeError: The collection does not exist, or a record has no id or a vector of the wrong size.
        """
        if records:
            await asyncio.to_thread(self._upsert, collection, list(records))

    @staticmethod
    def _record(row: tuple[Any, ...], include_vectors: bool) -> VectorRecord:
        record_id, blob, text, metadata = row

        return VectorRecord(record_id, _unpack(blob) if include_vectors else None, text, json.loads(metadata))

    def _search(self, collection: str, vector: Sequence[float], k: int, node: Filter | None, include_vectors: bool) -> list[Match]:
        info = self._require(collection)

        if len(vector) != info.dimension:
            raise KnowledgeError(f"The query vector has {len(vector)} numbers; '{collection}' holds {info.dimension}.", knowledge=collection, store=self.name)

        clause, params = _where(collection, node)
        rows = self._db.read(f"SELECT r.id, r.vector, r.text, r.metadata FROM oq_records r WHERE {clause}", tuple(params))
        vectors = [_unpack(row[1]) or () for row in rows]
        scored = sorted(zip(rows, vectors, scores_many(info.metric, vector, vectors), strict=True), key=lambda item: (-item[2], item[0][0]))[:k]

        return [
            Match(VectorRecord(row[0], vec if include_vectors else None, row[2], json.loads(row[3])), value)
            for row, vec, value in scored
        ]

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

        return await asyncio.to_thread(self._search, collection, list(vector), k, filter, include_vectors)

    def _keyword(self, collection: str, text: str, k: int, node: Filter | None) -> list[Match]:
        self._require(collection)
        words = list(dict.fromkeys(tokens(text)))

        if not words:
            return []

        query = " OR ".join('"' + word.replace('"', '""') + '"' for word in words)
        clause, params = _where(collection, node)
        rows = self._db.read(
            "SELECT r.id, r.vector, r.text, r.metadata, bm25(oq_records_fts) AS rank FROM oq_records_fts f "
            f"JOIN oq_records r ON r.rowid = f.rowid WHERE oq_records_fts MATCH ? AND {clause} ORDER BY rank, r.id LIMIT ?",
            (query, *params, k),
        )

        return [Match(self._record(row[:4], False), -float(row[4])) for row in rows]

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

        return await asyncio.to_thread(self._keyword, collection, text, k, filter)

    def _get(self, collection: str, ids: Sequence[str] | None, node: Filter | None, limit: int | None, include_vectors: bool) -> list[VectorRecord]:
        self._require(collection)
        clause, params = _where(collection, node)

        if ids is not None:
            if not ids:
                return []

            clause += f" AND r.id IN ({', '.join('?' * len(ids))})"
            params.extend(ids)

        sql = f"SELECT r.id, r.vector, r.text, r.metadata FROM oq_records r WHERE {clause} ORDER BY r.id"

        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)

        return [self._record(row, include_vectors) for row in self._db.read(sql, tuple(params))]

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

        return await asyncio.to_thread(self._get, collection, list(ids) if ids is not None else None, filter, limit, include_vectors)

    def _delete(self, collection: str, ids: Sequence[str] | None, node: Filter | None) -> None:
        self._require(collection)
        clause, params = _where(collection, node)

        if ids is not None:
            if not ids:
                return

            clause += f" AND r.id IN ({', '.join('?' * len(ids))})"
            params.extend(ids)

        with self._db.transaction("delete") as connection:
            connection.execute(f"DELETE FROM oq_records_fts WHERE rowid IN (SELECT r.rowid FROM oq_records r WHERE {clause})", params)
            connection.execute(f"DELETE FROM oq_records WHERE rowid IN (SELECT r.rowid FROM oq_records r WHERE {clause})", params)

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
        await asyncio.to_thread(self._delete, collection, list(ids) if ids is not None else None, filter)

    def _count(self, collection: str, node: Filter | None) -> int:
        self._require(collection)
        clause, params = _where(collection, node)

        return int(self._db.read(f"SELECT COUNT(*) FROM oq_records r WHERE {clause}", tuple(params))[0][0])

    async def count(self, collection: str, *, filter: Filter | None = None) -> int:
        """Count records.

        Args:
            collection: The collection's name.
            filter: Count only what passes this filter.

        Returns:
            The number of records.
        """
        check_filter(self, filter)

        return await asyncio.to_thread(self._count, collection, filter)

    async def close(self) -> None:
        """Release connections and files. Safe to call twice."""
        self._db.close()

    def __repr__(self) -> str:
        return f"SQLiteStore({self.path!r})"
