"""``MemoryStore``: a vector store in a Python dictionary. For tests, notebooks and small, short-lived indexes.

Exact search (every vector is compared; numpy makes it fast when installed), every filter, and BM25 keyword search.
Nothing is saved: the data is gone when the process ends.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence

from orqestra.core.errors import EmbeddingMismatchError, KnowledgeError
from orqestra.knowledge.filters import Filter, matches
from orqestra.knowledge.keyword import bm25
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

__all__ = ["MemoryStore"]


class _Collection:
    def __init__(self, info: CollectionInfo) -> None:
        self.info = info
        self.records: dict[str, VectorRecord] = {}


class MemoryStore:
    """A vector store held in a Python dictionary, for tests, notebooks and short-lived indexes.

    Search is exact, every filter is supported, and it ranks keywords with BM25, so hybrid search works. Nothing is
    saved: the data is gone when the process ends.

    Example:
        ```python
        from orqestra.knowledge import KnowledgeBase

        kb = KnowledgeBase("scratch", embedder="openai:text-embedding-3-small", store="memory")
        ```
    """

    name = "memory"
    capabilities = StoreCapabilities(keyword=True, persistent=False)

    def __init__(self) -> None:
        """Create an empty store."""
        self._collections: dict[str, _Collection] = {}
        self._lock = threading.Lock()

    def _get(self, name: str) -> _Collection:
        found = self._collections.get(name)

        if found is None:
            raise KnowledgeError(f"There is no collection named '{name}'.", knowledge=name, store=self.name)

        return found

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

        with self._lock:
            existing = self._collections.get(name)

            if existing is not None:
                if (existing.info.dimension, existing.info.metric) != (dimension, metric):
                    raise EmbeddingMismatchError(
                        expected=f"{existing.info.dimension} dimensions, {existing.info.metric}",
                        actual=f"{dimension} dimensions, {metric}",
                        knowledge=name,
                        store=self.name,
                    )

                return existing.info

            info = CollectionInfo(name, dimension, metric, dict(metadata or {}))
            self._collections[name] = _Collection(info)

            return info

    async def get_collection(self, name: str) -> CollectionInfo | None:
        """The collection's settings.

        Args:
            name: The collection's name.

        Returns:
            The settings, or None when there is no such collection.
        """
        found = self._collections.get(name)

        return found.info if found else None

    async def list_collections(self) -> list[str]:
        """The names of the collections in this store."""
        return sorted(self._collections)

    async def drop_collection(self, name: str) -> None:
        """Delete the collection and everything in it. Nothing happens if it does not exist.

        Args:
            name: The collection's name.
        """
        with self._lock:
            self._collections.pop(name, None)

    async def upsert(self, collection: str, records: Sequence[VectorRecord]) -> None:
        """Insert or replace records by id.

        Args:
            collection: The collection's name.
            records: Records whose vectors have the collection's dimension.

        Raises:
            KnowledgeError: The collection does not exist, or a record has no id or a vector of the wrong size.
        """
        target = self._get(collection)
        check_records(target.info, records, store=self.name)

        with self._lock:
            for record in records:
                target.records[record.id] = VectorRecord(record.id, tuple(float(x) for x in record.vector or ()), record.text, dict(record.metadata))

    def _passing(self, collection: str, filter: Filter | None) -> list[VectorRecord]:
        check_filter(self, filter)

        with self._lock:
            return [r for r in self._get(collection).records.values() if matches(filter, r.metadata)]

    @staticmethod
    def _shown(record: VectorRecord, include_vectors: bool) -> VectorRecord:
        return record if include_vectors else VectorRecord(record.id, None, record.text, record.metadata)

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
        info = self._get(collection).info

        if len(vector) != info.dimension:
            raise KnowledgeError(f"The query vector has {len(vector)} numbers; '{collection}' holds {info.dimension}.", knowledge=collection, store=self.name)

        candidates = self._passing(collection, filter)
        scored = zip(candidates, scores_many(info.metric, vector, [r.vector or () for r in candidates]), strict=True)
        best = sorted(scored, key=lambda pair: (-pair[1], pair[0].id))[:k]

        return [Match(self._shown(record, include_vectors), value) for record, value in best]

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
        candidates = {r.id: r for r in self._passing(collection, filter)}
        ranked = bm25(text, [(r.id, r.text) for r in candidates.values()], k=k)

        return [Match(self._shown(candidates[i], False), value) for i, value in ranked]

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
        if ids is not None:
            target = self._get(collection)

            with self._lock:
                found = [target.records[i] for i in ids if i in target.records]

            found = [r for r in found if matches(filter, r.metadata)] if filter is not None else found
        else:
            found = sorted(self._passing(collection, filter), key=lambda r: r.id)

        return [self._shown(r, include_vectors) for r in (found[:limit] if limit is not None else found)]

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

        target = self._get(collection)
        doomed = {r.id for r in self._passing(collection, filter)} if filter is not None else set(ids or ())

        if ids is not None and filter is not None:  # both: only the listed ids that also pass the filter
            doomed &= set(ids)

        with self._lock:
            for record_id in doomed:
                target.records.pop(record_id, None)

    async def count(self, collection: str, *, filter: Filter | None = None) -> int:
        """Count records.

        Args:
            collection: The collection's name.
            filter: Count only what passes this filter.

        Returns:
            The number of records.
        """
        return len(self._passing(collection, filter))

    async def close(self) -> None:
        """Release connections and files. Safe to call twice."""
        return None  # noqa: RET501

    def __repr__(self) -> str:
        return f"MemoryStore(collections={len(self._collections)})"
