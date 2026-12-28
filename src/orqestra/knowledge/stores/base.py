"""The ``VectorStore`` interface every vector database implements, and the records it stores.

A store keeps *collections*. Each collection has a fixed vector size and distance metric, and holds records: an id,
a vector, the text, and flat metadata. A store knows nothing about documents, chunks, embedders or tenants: the
knowledge base above it handles those, so writing a store for a new database means writing only this interface.

Scores are the same scale everywhere, higher is better:

* ``cosine``: cosine similarity, from -1 to 1.
* ``dot``: the dot product.
* ``euclidean``: minus the straight-line distance (0 is identical).

A store states what it can do in ``capabilities``. Anything outside them is refused before any call
(``UnsupportedFilterError`` for filters, ``KnowledgeError`` for the rest), never silently ignored.

Test a store with ``orqestra.knowledge.testing.check_vector_store``: every built-in store passes it, and a community
store should too.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from orqestra.core.errors import KnowledgeError, UnsupportedFilterError
from orqestra.knowledge.filters import ALL_OPERATORS, Filter, Scalar, operators_in

__all__ = [
    "CollectionInfo",
    "IndexKind",
    "Match",
    "Metric",
    "StoreCapabilities",
    "SupportsIndexes",
    "VectorRecord",
    "VectorStore",
    "check_collection_name",
    "check_filter",
    "check_records",
    "score",
]

Metric = Literal["cosine", "dot", "euclidean"]
#: Kinds of metadata index: exact strings, whole numbers, any numbers, true/false.
IndexKind = Literal["keyword", "integer", "float", "bool"]
INDEX_KINDS: frozenset[str] = frozenset({"keyword", "integer", "float", "bool"})
METRICS: frozenset[str] = frozenset({"cosine", "dot", "euclidean"})


@dataclass(frozen=True, slots=True)
class VectorRecord:
    """One item in a vector store.

    Attributes:
        id: A unique string.
        vector: The embedding, or None when a read did not ask for vectors.
        text: The text the vector stands for.
        metadata: Flat labels used by filters.
    """

    id: str
    vector: Sequence[float] | None
    text: str
    metadata: Mapping[str, Scalar] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Match:
    """A record found by a search.

    Attributes:
        record: The record.
        score: Higher is better, on the shared scale described in the module documentation.
    """

    record: VectorRecord
    score: float


@dataclass(frozen=True, slots=True)
class CollectionInfo:
    """A collection's settings, fixed when it was created.

    Attributes:
        name: The collection's name.
        dimension: The length of every vector in it.
        metric: ``"cosine"``, ``"dot"`` or ``"euclidean"``.
        metadata: What the creator recorded, such as the embedding model's name.
    """

    name: str
    dimension: int
    metric: Metric
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StoreCapabilities:
    """What a store can do.

    Attributes:
        keyword: Ranks by words itself (``keyword_search``). Stores without it get Orqestra's own keyword index.
        persistent: Data outlives the process.
        filters: Filter operators it runs (``"eq"``, ``"in"``, ``"and"``, ``"not"`` ...).
        metrics: Distance metrics it supports.
        max_batch: Most records per ``upsert`` call it accepts (the knowledge base sends smaller batches).
    """

    keyword: bool = False
    persistent: bool = False
    filters: frozenset[str] = ALL_OPERATORS
    metrics: frozenset[str] = METRICS
    max_batch: int | None = None


@runtime_checkable
class VectorStore(Protocol):
    """The interface to a vector database, the same whichever database is behind it.

    Implement this protocol to plug a new database into ``KnowledgeBase``. You do not need to subclass it: any
    class with these attributes and methods works. Every method is async and ids are strings. Check your
    implementation with ``orqestra.knowledge.testing.check_vector_store``.

    Attributes:
        name: A short name such as ``"sqlite"`` or ``"qdrant"``, used in errors and traces.
        capabilities: What this store can do. Anything outside it is refused before a call is made.

    Example:
        ```python
        from orqestra.knowledge.stores import MemoryStore, VectorRecord

        store = MemoryStore()
        await store.create_collection("notes", dimension=2)
        await store.upsert("notes", [VectorRecord("a", [1.0, 0.0], "east"), VectorRecord("b", [0.0, 1.0], "north")])
        best = await store.search("notes", [0.9, 0.1], k=1)
        best[0].record.text                 # 'east'
        ```
    """

    #: Short name ("sqlite", "qdrant" ...), used in errors and traces.
    name: str
    capabilities: StoreCapabilities

    async def create_collection(
        self, name: str, *, dimension: int, metric: Metric = "cosine", metadata: Mapping[str, str] | None = None
    ) -> CollectionInfo:
        """Create the collection, or return it if it exists with the same dimension and metric.

        Raises ``EmbeddingMismatchError`` if it exists with another dimension or metric.
        """
        ...

    async def get_collection(self, name: str) -> CollectionInfo | None:
        """The collection's settings, or ``None`` if there is no such collection."""
        ...

    async def list_collections(self) -> list[str]:
        """The names of the collections in this store."""
        ...

    async def drop_collection(self, name: str) -> None:
        """Delete the collection and everything in it. Nothing happens if it does not exist."""
        ...

    async def upsert(self, collection: str, records: Sequence[VectorRecord]) -> None:
        """Insert or replace records by id. Every record has a vector of the collection's dimension."""
        ...

    async def search(
        self,
        collection: str,
        vector: Sequence[float],
        *,
        k: int,
        filter: Filter | None = None,
        include_vectors: bool = False,
    ) -> list[Match]:
        """The ``k`` nearest records that pass ``filter``, best first."""
        ...

    async def keyword_search(self, collection: str, text: str, *, k: int, filter: Filter | None = None) -> list[Match]:
        """The ``k`` records that best match the words of ``text`` (BM25 or the store's own ranking), best first.
        Stores without ``capabilities.keyword`` raise ``KnowledgeError``."""
        ...

    async def get(
        self,
        collection: str,
        ids: Sequence[str] | None = None,
        *,
        filter: Filter | None = None,
        limit: int | None = None,
        include_vectors: bool = False,
    ) -> list[VectorRecord]:
        """Records by id (missing ids are skipped), or every record that passes ``filter`` (up to ``limit``)."""
        ...

    async def delete(self, collection: str, ids: Sequence[str] | None = None, *, filter: Filter | None = None) -> None:
        """Delete records by id, or every record that passes ``filter``. Give one of the two."""
        ...

    async def count(self, collection: str, *, filter: Filter | None = None) -> int:
        """The number of records in ``collection`` that pass ``filter`` (all of them when it is None)."""
        ...

    async def close(self) -> None:
        """Release connections and files. Safe to call twice."""
        ...


@runtime_checkable
class SupportsIndexes(Protocol):
    """A store whose database filters fast (or at all) only on indexed metadata fields, such as Qdrant: Qdrant Cloud
    refuses to filter on a field without an index. A knowledge base indexes the fields it filters on itself (the
    document id, the chunk number, the tenant) and the ones you list in ``indexes=``. Optional: stores without it
    filter on any field."""

    async def create_index(self, collection: str, field: str, kind: IndexKind, *, tenant: bool = False) -> None:
        """Index ``field`` (nothing happens if it is indexed already). ``tenant=True`` marks the field that separates
        tenants, so the database can keep each tenant's records together."""
        ...


# ------------------------------------------------------------------ checks every store uses
def check_collection_name(name: str) -> str:
    """Collection names: 3 to 63 letters, digits, ``_`` or ``-``, starting and ending with a letter or digit
    (the rules the strictest supported database, Chroma, applies)."""
    if not isinstance(name, str) or not (3 <= len(name) <= 63) or not name[0].isalnum() or not name[-1].isalnum() or not all(c.isalnum() or c in "_-" for c in name) or not name.isascii():
        raise ValueError(f"Collection name {name!r} is not allowed: use 3 to 63 letters, digits, '_' or '-', starting and ending with a letter or digit.")

    return name


def check_filter(store: VectorStore, node: Filter | None) -> None:
    """Refuse a filter the store cannot run, before any call is made.

    Args:
        store: The store that would run the filter.
        node: The filter, or None.

    Raises:
        UnsupportedFilterError: ``node`` is not a ``Filter``, or uses an operator the store does not support.
    """
    if node is None:
        return

    if not isinstance(node, Filter):
        raise UnsupportedFilterError(
            f"Vector stores take a filter built with F(...), not {type(node).__name__}. "
            "Convert a dictionary with orqestra.knowledge.filters.to_filter(...), or search through a KnowledgeBase, which accepts both.",
            store=store.name,
        )

    unsupported = operators_in(node) - set(store.capabilities.filters)

    if unsupported:
        raise UnsupportedFilterError(
            f"The {store.name} store cannot run filters with {', '.join(sorted(unsupported))}.", store=store.name
        )


def check_records(info: CollectionInfo, records: Sequence[VectorRecord], *, store: str) -> None:
    """Check that every record has an id and a vector of the collection's size. Store authors call this in ``upsert``.

    Args:
        info: The collection's settings.
        records: The records about to be written.
        store: The store's name, for the error.

    Raises:
        KnowledgeError: A record has no id, no vector, or a vector of the wrong size.
    """
    for record in records:
        if not record.id:
            raise KnowledgeError("Every record needs an id.", knowledge=info.name, store=store)

        if record.vector is None or len(record.vector) != info.dimension:
            size = "no vector" if record.vector is None else f"{len(record.vector)} numbers"

            raise KnowledgeError(
                f"Record {record.id!r} has {size}; collection '{info.name}' holds vectors of {info.dimension}.",
                knowledge=info.name,
                store=store,
            )


def check_metric(metric: str, store: VectorStore) -> None:
    """Refuse a distance metric the store does not support.

    Args:
        metric: The requested metric.
        store: The store.

    Raises:
        KnowledgeError: The metric is not in ``store.capabilities.metrics``.
    """
    if metric not in store.capabilities.metrics:
        raise KnowledgeError(f"The {store.name} store does not support the {metric!r} metric. Use one of {sorted(store.capabilities.metrics)}.", store=store.name)


def check_k(k: int) -> None:
    """Check that ``k`` is a whole number of at least 1.

    Args:
        k: The number of results asked for.

    Raises:
        ValueError: It is not.
    """
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be a whole number of at least 1, not {k!r}.")


# ------------------------------------------------------------------ the math, for stores that compute it themselves
def score(metric: Metric, left: Sequence[float], right: Sequence[float]) -> float:
    """Score one vector against another on the shared scale, where higher is better.

    For stores that do the arithmetic themselves. A zero vector scores 0 under cosine.

    Args:
        metric: ``"cosine"``, ``"dot"`` or ``"euclidean"``.
        left: One vector.
        right: The other, of the same length.

    Returns:
        The score.

    Example:
        ```python
        from orqestra.knowledge.stores.base import score

        score("euclidean", [0.0, 0.0], [3.0, 4.0])     # -5.0
        ```
    """
    if metric == "euclidean":
        return -math.sqrt(sum((a - b) * (a - b) for a, b in zip(left, right, strict=True)))

    dot = sum(a * b for a, b in zip(left, right, strict=True))

    if metric == "dot":
        return dot

    norms = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))

    return dot / norms if norms else 0.0


def scores_many(metric: Metric, query: Sequence[float], vectors: Sequence[Sequence[float]]) -> list[float]:
    """``score`` for many vectors at once, using numpy when it is installed.

    Args:
        metric: ``"cosine"``, ``"dot"`` or ``"euclidean"``.
        query: The vector to compare against.
        vectors: The vectors to score.

    Returns:
        One score per vector, in order.
    """
    if not vectors:
        return []

    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy is optional
        return [score(metric, query, vector) for vector in vectors]

    matrix = np.asarray(vectors, dtype=np.float64)
    q = np.asarray(query, dtype=np.float64)

    if metric == "euclidean":
        result: Any = -np.sqrt(((matrix - q) ** 2).sum(axis=1))
    elif metric == "dot":
        result = matrix @ q
    else:
        norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(q)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(norms > 0, (matrix @ q) / np.where(norms > 0, norms, 1.0), 0.0)

    return [float(x) for x in result]
