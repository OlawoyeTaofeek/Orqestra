"""``FaissStore``: FAISS (Facebook AI Similarity Search) as a vector store. ``pip install "orqestra[faiss]"``.

    FaissStore()                        # in memory
    FaissStore(path="./faiss-index")    # saved in a folder after every change, loaded again at start

* Exact search (a flat index): the right choice up to a few million vectors on one machine, fast because FAISS is
  native code. The index lives in this process; for several processes or machines use Qdrant or Chroma.
* Filters run before the search (FAISS's ID selector), so a filter never shortens the result list.
* FAISS stores only vectors; the text and metadata are kept next to the index (and saved with it).
* With the cosine metric vectors are stored normalised to length 1, so returned vectors are normalised.
* Keyword ranking is not offered here; a knowledge base adds its own keyword index for hybrid search.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from orqestra.core.errors import EmbeddingMismatchError, KnowledgeError, ProviderNotInstalledError, StorageError
from orqestra.knowledge.filters import Filter, matches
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

__all__ = ["FaissStore"]


def _libraries() -> tuple[Any, Any]:
    try:
        import faiss
        import numpy
    except ImportError as exc:
        raise ProviderNotInstalledError(
            "The FAISS store needs the faiss-cpu and numpy packages. Install them with: pip install \"orqestra[faiss]\"",
            provider="faiss",
            package="faiss-cpu",
        ) from exc

    return faiss, numpy


class _Collection:
    """One FAISS index and what FAISS does not keep: string ids, texts and metadata."""

    def __init__(self, info: CollectionInfo, index: Any) -> None:
        self.info = info
        self.index = index
        self.numbers: dict[str, int] = {}  # our id -> FAISS's int64 id
        self.records: dict[int, tuple[str, str, dict[str, Any]]] = {}  # FAISS id -> (our id, text, metadata)
        self.next = 1


class FaissStore:
    """A vector store on FAISS.

    Args:
        path: A folder to save to; each collection is two files there (``<name>.faiss`` and ``<name>.json``). Leave
            out to keep everything in memory.
    """

    name = "faiss"

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self._faiss, self._np = _libraries()
        self.path = Path(path) if path is not None else None
        self._collections: dict[str, _Collection] = {}
        self._lock = threading.RLock()
        self.capabilities = StoreCapabilities(keyword=False, persistent=path is not None)

        if self.path is not None:
            self.path.mkdir(parents=True, exist_ok=True)

            for meta in sorted(self.path.glob("*.json")):
                self._load(meta)

    # -------------------------------------------------------------- files
    def _load(self, meta: Path) -> None:
        index_file = meta.with_suffix(".faiss")

        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
            index = self._faiss.deserialize_index(self._np.frombuffer(index_file.read_bytes(), dtype="uint8"))
        except (OSError, ValueError, RuntimeError) as exc:
            raise StorageError(f"Could not load the FAISS collection in {meta}: {exc}", backend=self.name, operation="load", raw_error=exc) from exc

        info = CollectionInfo(data["name"], int(data["dimension"]), data["metric"], dict(data.get("metadata") or {}))
        collection = _Collection(info, index)
        collection.next = int(data.get("next", 1))

        for number, record_id, text, metadata in data["records"]:
            collection.numbers[record_id] = int(number)
            collection.records[int(number)] = (record_id, text, metadata)

        self._collections[info.name] = collection

    def _save(self, collection: _Collection) -> None:
        if self.path is None:
            return

        name = collection.info.name
        data = {
            "name": name,
            "dimension": collection.info.dimension,
            "metric": collection.info.metric,
            "metadata": dict(collection.info.metadata),
            "next": collection.next,
            "records": [[number, record_id, text, metadata] for number, (record_id, text, metadata) in collection.records.items()],
        }

        try:  # write both files beside the old ones, then swap them in, so a crash never leaves half a file
            index_tmp = self.path / f"{name}.faiss.tmp"
            meta_tmp = self.path / f"{name}.json.tmp"
            index_tmp.write_bytes(self._faiss.serialize_index(collection.index).tobytes())
            meta_tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            os.replace(index_tmp, self.path / f"{name}.faiss")
            os.replace(meta_tmp, self.path / f"{name}.json")
        except OSError as exc:
            raise StorageError(f"Could not save the FAISS collection '{name}' in {self.path}: {exc}", backend=self.name, operation="save", raw_error=exc) from exc

    # -------------------------------------------------------------- helpers
    def _get(self, name: str) -> _Collection:
        found = self._collections.get(name)

        if found is None:
            raise KnowledgeError(f"There is no collection named '{name}'.", knowledge=name, store=self.name)

        return found

    def _matrix(self, info: CollectionInfo, vectors: Sequence[Sequence[float]]) -> Any:
        matrix = self._np.asarray(vectors, dtype="float32").reshape(len(vectors), info.dimension)

        if info.metric == "cosine":
            matrix = self._np.ascontiguousarray(matrix)
            self._faiss.normalize_L2(matrix)

        return matrix

    def _ids(self, numbers: Sequence[int]) -> Any:
        return self._np.asarray(list(numbers), dtype="int64")

    def _record(self, collection: _Collection, number: int, include_vectors: bool) -> VectorRecord:
        record_id, text, metadata = collection.records[number]
        vector = tuple(float(x) for x in collection.index.reconstruct(int(number))) if include_vectors else None

        return VectorRecord(record_id, vector, text, dict(metadata))

    def _passing(self, collection: _Collection, node: Filter | None) -> list[int]:
        return [n for n, (_, _, metadata) in collection.records.items() if matches(node, metadata)]

    # -------------------------------------------------------------- collections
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

            flat = self._faiss.IndexFlatL2(dimension) if metric == "euclidean" else self._faiss.IndexFlatIP(dimension)
            info = CollectionInfo(name, dimension, metric, dict(metadata or {}))
            collection = _Collection(info, self._faiss.IndexIDMap2(flat))
            self._collections[name] = collection
            await asyncio.to_thread(self._save, collection)

            return info

    async def get_collection(self, name: str) -> CollectionInfo | None:
        found = self._collections.get(name)

        return found.info if found else None

    async def list_collections(self) -> list[str]:
        return sorted(self._collections)

    async def drop_collection(self, name: str) -> None:
        with self._lock:
            self._collections.pop(name, None)

            if self.path is not None:
                for suffix in (".faiss", ".json"):
                    (self.path / f"{name}{suffix}").unlink(missing_ok=True)

    # -------------------------------------------------------------- records
    def _upsert(self, collection: _Collection, records: Sequence[VectorRecord]) -> None:
        with self._lock:
            replaced = [collection.numbers[r.id] for r in records if r.id in collection.numbers]

            if replaced:
                collection.index.remove_ids(self._faiss.IDSelectorBatch(self._ids(replaced)))

            numbers: list[int] = []

            for record in records:
                number = collection.numbers.get(record.id)

                if number is None:
                    number = collection.next
                    collection.next += 1
                    collection.numbers[record.id] = number

                collection.records[number] = (record.id, record.text, dict(record.metadata))
                numbers.append(number)

            collection.index.add_with_ids(self._matrix(collection.info, [r.vector or () for r in records]), self._ids(numbers))
            self._save(collection)

    async def upsert(self, collection: str, records: Sequence[VectorRecord]) -> None:
        if not records:
            return

        target = self._get(collection)
        check_records(target.info, records, store=self.name)
        unique = list({r.id: r for r in records}.values())  # the last record for an id wins, as in other stores
        await asyncio.to_thread(self._upsert, target, unique)

    def _search(self, collection: _Collection, vector: Sequence[float], k: int, node: Filter | None, include_vectors: bool) -> list[Match]:
        with self._lock:
            if node is None:
                allowed = None
                available = len(collection.records)
            else:
                allowed = self._passing(collection, node)
                available = len(allowed)

            if available == 0:
                return []

            params = self._faiss.SearchParameters(sel=self._faiss.IDSelectorBatch(self._ids(allowed))) if allowed is not None else None
            distances, numbers = collection.index.search(self._matrix(collection.info, [vector]), min(k, available), params=params)
            found: list[Match] = []

            for distance, number in zip(distances[0], numbers[0], strict=True):
                if number < 0:
                    continue

                value = -float(self._np.sqrt(max(float(distance), 0.0))) if collection.info.metric == "euclidean" else float(distance)
                found.append(Match(self._record(collection, int(number), include_vectors), value))

            return sorted(found, key=lambda m: (-m.score, m.record.id))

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
        check_filter(self, filter)
        target = self._get(collection)

        if len(vector) != target.info.dimension:
            raise KnowledgeError(f"The query vector has {len(vector)} numbers; '{collection}' holds {target.info.dimension}.", knowledge=collection, store=self.name)

        return await asyncio.to_thread(self._search, target, list(vector), k, filter, include_vectors)

    async def keyword_search(self, collection: str, text: str, *, k: int, filter: Filter | None = None) -> list[Match]:
        raise KnowledgeError(
            "The FAISS store does not rank by keywords. A knowledge base adds its own keyword index for keyword and hybrid search.",
            knowledge=collection,
            store=self.name,
        )

    async def get(
        self,
        collection: str,
        ids: Sequence[str] | None = None,
        *,
        filter: Filter | None = None,
        limit: int | None = None,
        include_vectors: bool = False,
    ) -> list[VectorRecord]:
        check_filter(self, filter)
        target = self._get(collection)

        with self._lock:
            if ids is not None:
                numbers = [target.numbers[i] for i in ids if i in target.numbers]
                numbers = [n for n in numbers if matches(filter, target.records[n][2])]
            else:
                numbers = self._passing(target, filter)

            records = sorted((self._record(target, n, include_vectors) for n in numbers), key=lambda r: r.id)

        return records[:limit] if limit is not None else records

    def _delete(self, collection: _Collection, ids: Sequence[str] | None, node: Filter | None) -> None:
        with self._lock:
            if node is not None:
                numbers = set(self._passing(collection, node))

                if ids is not None:
                    numbers &= {collection.numbers[i] for i in ids if i in collection.numbers}
            else:
                numbers = {collection.numbers[i] for i in ids or () if i in collection.numbers}

            if not numbers:
                return

            collection.index.remove_ids(self._faiss.IDSelectorBatch(self._ids(sorted(numbers))))

            for number in numbers:
                record_id, _, _ = collection.records.pop(number)
                collection.numbers.pop(record_id, None)

            self._save(collection)

    async def delete(self, collection: str, ids: Sequence[str] | None = None, *, filter: Filter | None = None) -> None:
        if ids is None and filter is None:
            raise ValueError("delete() needs ids or a filter; to remove everything, drop the collection.")

        check_filter(self, filter)
        await asyncio.to_thread(self._delete, self._get(collection), list(ids) if ids is not None else None, filter)

    async def count(self, collection: str, *, filter: Filter | None = None) -> int:
        check_filter(self, filter)
        target = self._get(collection)

        with self._lock:
            return len(target.records) if filter is None else len(self._passing(target, filter))

    async def close(self) -> None:
        return None

    def __repr__(self) -> str:
        return f"FaissStore(path={str(self.path)!r})" if self.path else "FaissStore(memory)"
