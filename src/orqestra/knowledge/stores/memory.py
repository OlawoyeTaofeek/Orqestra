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
    """A vector store held in memory."""

    name = "memory"
    capabilities = StoreCapabilities(keyword=True, persistent=False)

    def __init__(self) -> None:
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
        found = self._collections.get(name)

        return found.info if found else None

    async def list_collections(self) -> list[str]:
        return sorted(self._collections)

    async def drop_collection(self, name: str) -> None:
        with self._lock:
            self._collections.pop(name, None)

    async def upsert(self, collection: str, records: Sequence[VectorRecord]) -> None:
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
        check_k(k)
        info = self._get(collection).info

        if len(vector) != info.dimension:
            raise KnowledgeError(f"The query vector has {len(vector)} numbers; '{collection}' holds {info.dimension}.", knowledge=collection, store=self.name)

        candidates = self._passing(collection, filter)
        scored = zip(candidates, scores_many(info.metric, vector, [r.vector or () for r in candidates]), strict=True)
        best = sorted(scored, key=lambda pair: (-pair[1], pair[0].id))[:k]

        return [Match(self._shown(record, include_vectors), value) for record, value in best]

    async def keyword_search(self, collection: str, text: str, *, k: int, filter: Filter | None = None) -> list[Match]:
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
        if ids is not None:
            target = self._get(collection)

            with self._lock:
                found = [target.records[i] for i in ids if i in target.records]

            found = [r for r in found if matches(filter, r.metadata)] if filter is not None else found
        else:
            found = sorted(self._passing(collection, filter), key=lambda r: r.id)

        return [self._shown(r, include_vectors) for r in (found[:limit] if limit is not None else found)]

    async def delete(self, collection: str, ids: Sequence[str] | None = None, *, filter: Filter | None = None) -> None:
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
        return len(self._passing(collection, filter))

    async def close(self) -> None:
        return None

    def __repr__(self) -> str:
        return f"MemoryStore(collections={len(self._collections)})"
