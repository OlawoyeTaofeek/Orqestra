"""``KnowledgeBase``: add documents, search them, and give the search to an agent as a tool.

    import orqestra as oq
    from orqestra.knowledge import KnowledgeBase, F

    kb = KnowledgeBase("shop-docs", embedder="openai:text-embedding-3-small")   # a SQLite file, nothing to install
    kb.add("docs/")                                                              # files, folders, web pages, Documents
    kb.add_text("We open 8am to 6pm, Monday to Saturday.", source="opening-hours")

    hits = kb.search("When can I return shoes?", k=4)                           # hybrid search by default
    hits = kb.search("ORD-1001", mode="keyword", filter=F("year") >= 2024)

    agent = oq.Agent("openai:gpt-4o-mini", tools=[kb.as_tool("search_policies", "The shop's policies and FAQs.")])

Search modes
------------
* ``"dense"``: nearest vectors (meaning).
* ``"keyword"``: BM25 on the words (exact names, codes, numbers).
* ``"hybrid"``: both, fused by rank (reciprocal rank fusion). Usually the best.
* ``"auto"`` (the default): hybrid when keyword ranking is available, else dense.

``mmr=0.5`` (maximal marginal relevance) trades a little relevance for variety, so five hits are not five copies of
the same paragraph: 1.0 is pure relevance, 0.0 pure variety.

Keyword ranking comes from the store (memory and SQLite rank words themselves) or from a keyword index the knowledge
base keeps beside it: pass ``keyword_index=SQLiteStore("keywords.db")`` with FAISS, Qdrant or Chroma. A store that
keeps nothing on disk gets an in-memory one automatically.

Adding is idempotent
--------------------
A document is identified by its ``id`` (or ``source``). Adding it again does nothing if its text, metadata and
splitter are unchanged, and replaces all of its chunks if anything changed, so re-running an import is cheap and
never leaves duplicates. The collection records the embedding model; searching or adding with another model raises
``EmbeddingMismatchError`` instead of returning wrong results.

Tenants
-------
With ``tenant_key="tenant"`` (the default), a run whose context has ``attributes={"tenant": "shop-42"}`` adds
documents for that tenant only and searches only that tenant's documents. The tenant comes from your application's
context, never from the model, and a tool built with ``as_tool`` cannot widen it. ``require_tenant=True`` refuses
any add or search without one.

Cost and traces
---------------
Embedding calls are charged to the run's budget (and stop when it is spent). Each add emits ``KnowledgeIndexed`` and
each search ``KnowledgeSearched`` (chunk ids, sources and scores, not the question), so retrieval shows up in traces.
"""

from __future__ import annotations

import asyncio
import math
import os
import time
from collections.abc import Coroutine, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from orqestra.core.context import current_run_context, emit_event
from orqestra.core.errors import EmbeddingMismatchError, KnowledgeError
from orqestra.core.events import KnowledgeIndexed, KnowledgeSearched
from orqestra.core.usage import Usage
from orqestra.knowledge.embed import Embedder, EmbedderLike, as_embedder
from orqestra.knowledge.filters import F, Filter, FilterLike, all_of
from orqestra.knowledge.keyword import reciprocal_rank_fusion
from orqestra.knowledge.load import aload_url, read_path
from orqestra.knowledge.split import AsyncSplitter, Splitter, recursive
from orqestra.knowledge.stores import MemoryStore, SQLiteStore, create_store
from orqestra.knowledge.stores.base import INDEX_KINDS, IndexKind, Match, Metric, SupportsIndexes, VectorRecord, VectorStore, check_collection_name
from orqestra.knowledge.types import RESERVED, Chunk, Document, Hit, check_metadata, chunk_id, content_hash, document_id, document_key
from orqestra.llm.streaming import run_sync
from orqestra.tools.decorator import FunctionTool, tool
from orqestra.tools.output import ToolOutput

__all__ = ["AddResult", "KnowledgeBase", "Retriever", "SearchMode"]

SearchMode = Literal["auto", "dense", "keyword", "hybrid"]
Source = Document | str | os.PathLike[str] | Iterable[Document]
_MODES = ("auto", "dense", "keyword", "hybrid")
_DOCUMENT = RESERVED["document"]
_HASH = RESERVED["hash"]


@dataclass(frozen=True, slots=True)
class AddResult:
    """What an ``add`` did.

    Attributes:
        documents: Documents indexed (new or changed).
        chunks: Chunks embedded and stored.
        unchanged: Documents already indexed as they are (nothing was embedded for them).
        skipped: Sources that could not be read, as ``"source: reason"``.
        cost_usd: What embedding cost; ``None`` when unknown or free.
    """

    documents: int = 0
    chunks: int = 0
    unchanged: int = 0
    skipped: tuple[str, ...] = ()
    cost_usd: float | None = None
    usage: Usage | None = None


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    norms = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))

    return sum(a * b for a, b in zip(left, right, strict=True)) / norms if norms else 0.0


def _mmr(query: Sequence[float], candidates: list[Match], k: int, balance: float) -> list[Match]:
    """Pick ``k`` candidates one by one: relevant to the query, and unlike the ones already picked."""
    chosen: list[Match] = []
    left = [c for c in candidates if c.record.vector is not None]
    relevance = {id(c): _cosine(query, c.record.vector or ()) for c in left}

    while left and len(chosen) < k:
        def value(candidate: Match) -> float:
            overlap = max((_cosine(candidate.record.vector or (), c.record.vector or ()) for c in chosen), default=0.0)

            return balance * relevance[id(candidate)] - (1 - balance) * overlap

        best = max(left, key=value)
        chosen.append(best)
        left.remove(best)

    return chosen


class KnowledgeBase:
    """Documents you can search, by meaning and by words.

    Args:
        name: The collection's name: 3 to 63 letters, digits, ``_`` or ``-``.
        embedder: A model name (``"openai:text-embedding-3-small"``) or an ``Embedder``.
        store: A ``VectorStore``, a store name (``"memory"``, ``"sqlite"``, ``"faiss"``, ``"qdrant"``, ``"chroma"``
            or a plugin's), or ``None`` for a SQLite file at ``.orqestra/knowledge.db``.
        split: How documents are cut into chunks (default ``split.recursive(1000, 150)``).
        metric: ``"cosine"`` (default), ``"dot"`` or ``"euclidean"``. Fixed when the collection is created.
        keyword_index: Where keyword ranking comes from for a store that has none (see the module docs).
        tenant_key: The run-context attribute (and metadata key) that separates tenants. ``None`` turns it off.
        require_tenant: Refuse to add or search without a tenant.
        batch_size: Chunks embedded and written together.
        indexes: Metadata fields you filter on, and their kind (``{"lang": "keyword", "year": "integer"}``), for
            stores that filter only on indexed fields (Qdrant Cloud). The document id, chunk number and tenant field
            are indexed without asking. Other stores ignore it.
    """

    def __init__(
        self,
        name: str,
        *,
        embedder: EmbedderLike,
        store: VectorStore | str | None = None,
        split: Splitter | None = None,
        metric: Metric = "cosine",
        keyword_index: VectorStore | None = None,
        tenant_key: str | None = "tenant",
        require_tenant: bool = False,
        batch_size: int = 128,
        indexes: Mapping[str, IndexKind] | None = None,
    ) -> None:
        self.name = check_collection_name(name)
        self.embedder: Embedder = as_embedder(embedder)
        self.store: VectorStore = create_store(store) if isinstance(store, str) else store if store is not None else SQLiteStore()
        self.splitter: Splitter = split or recursive()
        self.metric: Metric = metric
        self.tenant_key = tenant_key
        self.require_tenant = require_tenant
        self.batch_size = max(1, batch_size)

        if keyword_index is not None and not keyword_index.capabilities.keyword:
            raise KnowledgeError(f"keyword_index must rank by keywords; the {keyword_index.name} store does not. Use SQLiteStore or MemoryStore.", knowledge=name)

        if self.store.capabilities.keyword:
            self._keywords: VectorStore | None = None if keyword_index is None else keyword_index
        elif keyword_index is not None:
            self._keywords = keyword_index
        elif not self.store.capabilities.persistent:
            self._keywords = MemoryStore()  # both forget everything at exit, so they cannot disagree
        else:
            self._keywords = None

        if tenant_key is not None:
            check_metadata({tenant_key: "x"}, where="tenant_key")

        self.indexes: dict[str, IndexKind] = dict(indexes or {})

        for field_name, kind in self.indexes.items():
            if kind not in INDEX_KINDS:
                raise ValueError(f"indexes[{field_name!r}] must be one of {sorted(INDEX_KINDS)}, not {kind!r}.")

        self._indexed = False

        self._keywords_checked = False

    # -------------------------------------------------------------- small helpers
    def __repr__(self) -> str:
        return f"KnowledgeBase({self.name!r}, store={self.store.name}, embedder={self.embedder.name!r})"

    @property
    def keyword_ready(self) -> bool:
        """Keyword and hybrid search are available."""
        return self.store.capabilities.keyword or self._keywords is not None

    def _keyword_store(self) -> VectorStore:
        if self._keywords is not None:
            return self._keywords

        if self.store.capabilities.keyword:
            return self.store

        raise KnowledgeError(
            f"Keyword and hybrid search need keyword ranking, which the {self.store.name} store does not have. Create the "
            "knowledge base with keyword_index=SQLiteStore('keywords.db') (kept beside it, saved to disk), or use mode='dense'.",
            knowledge=self.name,
            store=self.store.name,
        )

    def _tenant(self, explicit: str | None) -> str | None:
        tenant = explicit

        if tenant is None and self.tenant_key is not None:
            ctx = current_run_context()
            value = ctx.attributes.get(self.tenant_key) if ctx is not None else None
            tenant = str(value) if value is not None else None

        if tenant is None and self.require_tenant:
            raise KnowledgeError(
                f"'{self.name}' requires a tenant: set attributes={{'{self.tenant_key}': ...}} on the run context, or pass tenant=.",
                knowledge=self.name,
            )

        return tenant

    def _scope(self, tenant: str | None, extra: FilterLike | None = None) -> Filter | None:
        tenant_filter = F(self.tenant_key) == tenant if tenant is not None and self.tenant_key is not None else None

        return all_of(extra, tenant_filter)

    def _check_embedder(self, metadata: Mapping[str, str]) -> None:
        recorded = metadata.get("embedder")

        if recorded and recorded != self.embedder.name:
            raise EmbeddingMismatchError(expected=recorded, actual=self.embedder.name, knowledge=self.name, store=self.store.name)

    async def _ensure_collection(self, dimension: int) -> None:
        info = await self.store.create_collection(
            self.name, dimension=dimension, metric=self.metric, metadata={"embedder": self.embedder.name, "created_by": "orqestra"}
        )
        self._check_embedder(info.metadata)
        await self._ensure_indexes()
        await self._ensure_keywords()

    async def _ensure_indexes(self) -> None:
        """Once per process: index the fields this knowledge base filters on, in stores that need it (Qdrant Cloud
        refuses filters on fields without an index)."""
        if self._indexed or not isinstance(self.store, SupportsIndexes):
            return

        wanted: list[tuple[str, IndexKind, bool]] = [
            (_DOCUMENT, "keyword", False),
            (RESERVED["chunk"], "integer", False),
            (RESERVED["source"], "keyword", False),
        ]

        if self.tenant_key is not None:
            wanted.append((self.tenant_key, "keyword", True))

        wanted.extend((field_name, kind, False) for field_name, kind in self.indexes.items() if field_name != self.tenant_key)

        for field_name, kind, is_tenant in wanted:
            await self.store.create_index(self.name, field_name, kind, tenant=is_tenant)

        self._indexed = True

    async def _ensure_keywords(self) -> None:
        if self._keywords is not None:
            await self._keywords.create_collection(self.name, dimension=1, metadata={"embedder": "keywords-only"})

    async def _check_keywords(self) -> None:
        """Once per process: a keyword index added after documents were stored would miss them, so say so."""
        if self._keywords is None or self._keywords_checked:
            return

        stored = await self.store.count(self.name)
        indexed = await self._keywords.count(self.name) if await self._keywords.get_collection(self.name) is not None else 0

        if indexed != stored:
            raise KnowledgeError(
                f"The keyword index of '{self.name}' holds {indexed} chunks but the store holds {stored}: it was added or "
                "changed after documents were stored. Call rebuild_keyword_index() once (it copies the stored text; "
                "nothing is embedded again), or search with mode='dense'.",
                knowledge=self.name,
                store=self.store.name,
            )

        self._keywords_checked = True

    async def arebuild_keyword_index(self) -> int:
        """Fill the keyword index from the store's chunks (no embedding calls). Returns the number of chunks copied."""
        if self._keywords is None:
            raise KnowledgeError(f"'{self.name}' has no separate keyword index to rebuild (its store ranks keywords itself).", knowledge=self.name)

        if await self.store.get_collection(self.name) is None:
            return 0

        await self._keywords.drop_collection(self.name)
        await self._ensure_keywords()
        records = await self.store.get(self.name)

        for offset in range(0, len(records), self.batch_size):
            batch = records[offset : offset + self.batch_size]
            await self._keywords.upsert(self.name, [VectorRecord(r.id, [1.0], r.text, r.metadata) for r in batch])

        self._keywords_checked = False

        return len(records)

    def rebuild_keyword_index(self) -> int:
        """Synchronous twin of ``arebuild_keyword_index``."""
        return run_sync(self.arebuild_keyword_index())

    # -------------------------------------------------------------- adding
    async def _collect(self, sources: Sequence[Source], metadata: Mapping[str, Any] | None) -> tuple[list[Document], list[str]]:
        documents: list[Document] = []
        skipped: list[str] = []

        for source in sources:
            if isinstance(source, Document):
                documents.append(source)
            elif isinstance(source, str) and source.startswith(("http://", "https://")):
                documents.extend(await aload_url(source))
            elif isinstance(source, str | os.PathLike):
                found, missed = await asyncio.to_thread(read_path, source)
                documents.extend(found)
                skipped.extend(missed)
            elif isinstance(source, Iterable):
                for item in source:
                    if not isinstance(item, Document):
                        raise TypeError(f"add() takes Documents, paths and web addresses; got {type(item).__name__} in a list.")

                    documents.append(item)
            else:
                raise TypeError(f"add() takes Documents, paths and web addresses; got {type(source).__name__}.")

        if metadata:
            extra = check_metadata(metadata)
            documents = [replace(d, metadata={**extra, **d.metadata}) for d in documents]

        return documents, skipped

    async def aadd(self, *sources: Source, metadata: Mapping[str, Any] | None = None, tenant: str | None = None) -> AddResult:
        """Add documents: ``Document`` objects (or lists of them), file and folder paths, or ``https://`` addresses.

        ``metadata`` is added to every document. Unreadable files in a folder are skipped and listed in the result.

        Raises:
            DocumentLoadError: A single file or web address could not be read.
            EmbeddingMismatchError: The collection was built with another embedding model.
            BudgetExceededError: The run's budget ran out while embedding (what was stored so far stays).
        """
        documents, skipped = await self._collect(sources, metadata)

        return await self._index(documents, skipped, self._tenant(tenant))

    async def aadd_text(
        self,
        text: str,
        *,
        source: str = "",
        id: str = "",
        title: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        tenant: str | None = None,
    ) -> AddResult:
        """Add one text. ``source`` names it in citations; ``id`` (or ``source``) lets you replace it later."""
        return await self._index([Document(text, source=source, id=id, title=title, metadata=metadata or {})], [], self._tenant(tenant))

    async def _existing_hashes(self, ids: list[str]) -> dict[str, str]:
        if await self.store.get_collection(self.name) is None:
            return {}

        found: dict[str, str] = {}

        for offset in range(0, len(ids), 100):
            batch = ids[offset : offset + 100]
            node = F(_DOCUMENT).is_in(batch) & (F(RESERVED["chunk"]) == 0)

            for record in await self.store.get(self.name, filter=node):
                found[str(record.metadata.get(_DOCUMENT))] = str(record.metadata.get(_HASH, ""))

        return found

    async def _index(self, documents: list[Document], skipped: list[str], tenant: str | None) -> AddResult:
        started = time.perf_counter()
        prepared: dict[str, tuple[Document, dict[str, Any], str]] = {}

        for document in documents:
            stored_id = document_id(document_key(document), tenant=tenant)
            metadata: dict[str, Any] = dict(document.metadata)

            if tenant is not None and self.tenant_key is not None:
                metadata[self.tenant_key] = tenant

            prepared[stored_id] = (document, metadata, content_hash(document.text, metadata, self.splitter.name))  # the last copy wins

        existing = await self._existing_hashes(list(prepared))
        unchanged = [i for i, (_, _, h) in prepared.items() if existing.get(i) == h]
        changed = [i for i in prepared if i not in unchanged]
        records: list[tuple[Chunk, str]] = []
        empty: list[str] = []
        usage: Usage | None = None

        for stored_id in changed:
            document, metadata, digest = prepared[stored_id]

            if isinstance(self.splitter, AsyncSplitter):  # it calls a model (semantic): await it and count the cost
                split_result = await self.splitter.asplit(document.text)
                pieces = split_result.pieces

                if split_result.usage is not None:
                    usage = split_result.usage if usage is None else usage + split_result.usage
            else:
                pieces = self.splitter(document.text)

            if not pieces:
                empty.append(f"{document.source or document.id or 'a document'}: no text")
                continue

            for index, piece in enumerate(pieces):
                chunk = Chunk(
                    id=chunk_id(stored_id, index),
                    text=piece.text,
                    document_id=stored_id,
                    source=document.source,
                    index=index,
                    start=piece.start,
                    end=piece.end,
                    title=document.title,
                    metadata={**metadata, **({"section": piece.heading} if piece.heading else {})},
                )
                records.append((chunk, digest))

        # Each document's chunk 0 carries its hash and is written last: a crash part-way leaves no hash, so the next
        # add indexes the document again instead of trusting half of it.
        records.sort(key=lambda item: item[0].index == 0)
        stale = [i for i in changed if i in existing]

        if stale:
            await self._delete_ids(stale)

        info = await self.store.get_collection(self.name)
        ready = info is not None

        if info is not None and records:
            self._check_embedder(info.metadata)  # before paying for any embedding
            await self._ensure_indexes()
            await self._ensure_keywords()

        for offset in range(0, len(records), self.batch_size):
            batch = records[offset : offset + self.batch_size]
            embedded = await self.embedder.embed([chunk.text for chunk, _ in batch], purpose="document")

            if embedded.usage is not None:
                usage = embedded.usage if usage is None else usage + embedded.usage

            if not ready:
                await self._ensure_collection(len(embedded.vectors[0]))
                ready = True

            await self.store.upsert(
                self.name,
                [VectorRecord(c.id, v, c.text, c.to_payload(content_hash=d)) for (c, d), v in zip(batch, embedded.vectors, strict=True)],
            )

            if self._keywords is not None:
                await self._keywords.upsert(self.name, [VectorRecord(c.id, [1.0], c.text, c.to_payload(content_hash=d)) for c, d in batch])

        indexed = len({c.document_id for c, _ in records})
        result = AddResult(
            documents=indexed,
            chunks=len(records),
            unchanged=len(unchanged),
            skipped=tuple(skipped + empty),
            cost_usd=usage.cost_usd if usage is not None else None,
            usage=usage,
        )
        emit_event(
            KnowledgeIndexed(
                knowledge=self.name,
                store=self.store.name,
                documents=result.documents,
                chunks=result.chunks,
                unchanged=result.unchanged,
                skipped=list(result.skipped),
                embedding_model=self.embedder.name,
                cost_usd=result.cost_usd,
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
        )

        return result

    # -------------------------------------------------------------- searching
    async def _search(
        self,
        query: str,
        *,
        k: int,
        mode: SearchMode,
        filter: FilterLike | None,
        mmr: float | None,
        fetch_k: int | None,
        min_score: float | None,
        tenant: str | None,
    ) -> tuple[list[Hit], Usage | None]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("The search query is empty.")

        if mode not in _MODES:
            raise ValueError(f"mode must be one of {', '.join(_MODES)}, not {mode!r}.")

        if mmr is not None and not 0.0 <= mmr <= 1.0:
            raise ValueError("mmr must be between 0 (variety) and 1 (relevance).")

        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a whole number of at least 1.")

        started = time.perf_counter()
        scope = self._scope(self._tenant(tenant), filter)
        resolved = ("hybrid" if self.keyword_ready else "dense") if mode == "auto" else mode
        info = await self.store.get_collection(self.name)
        hits: list[Hit] = []
        usage: Usage | None = None

        if info is not None:
            self._check_embedder(info.metadata)
            pool = fetch_k or (max(k * 4, 20) if mmr is not None or resolved == "hybrid" else k)
            dense: list[Match] = []
            keyword: list[Match] = []
            query_vector: list[float] = []

            if resolved in ("dense", "hybrid"):
                embedded = await self.embedder.embed([query], purpose="query")
                usage = embedded.usage
                query_vector = embedded.vectors[0]
                dense = await self.store.search(self.name, query_vector, k=pool, filter=scope, include_vectors=mmr is not None)

                if min_score is not None:
                    dense = [m for m in dense if m.score >= min_score]

            if resolved in ("keyword", "hybrid"):
                index = self._keyword_store()
                await self._check_keywords()
                keyword = await index.keyword_search(self.name, query, k=pool, filter=scope)

            hits = self._rank(resolved, dense, keyword, query_vector, k=k, mmr=mmr)

        emit_event(
            KnowledgeSearched(
                knowledge=self.name,
                store=self.store.name,
                mode=resolved,
                k=k,
                query_chars=len(query),
                hits=[{"id": h.id, "source": h.source, "score": round(h.score, 6)} for h in hits],
                embedding_model=self.embedder.name,
                cost_usd=usage.cost_usd if usage is not None else None,
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
        )

        return hits, usage

    def _rank(self, mode: str, dense: list[Match], keyword: list[Match], query_vector: list[float], *, k: int, mmr: float | None) -> list[Hit]:
        def hit(match: Match, rank: int, value: float, scores: dict[str, float]) -> Hit:
            vector = tuple(match.record.vector) if match.record.vector is not None else None

            return Hit(Chunk.from_payload(match.record.id, match.record.text, match.record.metadata), value, rank, scores, vector)

        if mode == "keyword":
            return [hit(m, n, m.score, {"keyword": m.score}) for n, m in enumerate(keyword[:k], start=1)]

        if mmr is not None and dense:
            dense = _mmr(query_vector, dense, len(dense), mmr)

        if mode == "dense":
            return [hit(m, n, m.score, {"dense": m.score}) for n, m in enumerate(dense[:k], start=1)]

        by_id = {m.record.id: m for m in [*keyword, *dense]}  # dense last: its record may carry the vector
        dense_scores = {m.record.id: m.score for m in dense}
        keyword_scores = {m.record.id: m.score for m in keyword}
        fused = reciprocal_rank_fusion([[m.record.id for m in dense], [m.record.id for m in keyword]])
        results = []

        for n, (record_id, value) in enumerate(fused[:k], start=1):
            scores = {"fused": value}

            if record_id in dense_scores:
                scores["dense"] = dense_scores[record_id]

            if record_id in keyword_scores:
                scores["keyword"] = keyword_scores[record_id]

            results.append(hit(by_id[record_id], n, value, scores))

        return results

    async def asearch(
        self,
        query: str,
        *,
        k: int = 4,
        mode: SearchMode = "auto",
        filter: FilterLike | None = None,
        mmr: float | None = None,
        fetch_k: int | None = None,
        min_score: float | None = None,
        tenant: str | None = None,
    ) -> list[Hit]:
        """The ``k`` best chunks for ``query``, best first. An empty knowledge base returns ``[]``.

        Args:
            k: How many hits.
            mode: ``"auto"``, ``"dense"``, ``"keyword"`` or ``"hybrid"`` (see the module docs).
            filter: A metadata filter (``F("lang") == "yo"`` or ``{"lang": "yo"}``). Combined with the tenant.
            mmr: Between 0 and 1 to diversify the hits (dense and hybrid); ``None`` for plain ranking.
            fetch_k: Candidates fetched before fusion or MMR (default ``max(4k, 20)``).
            min_score: Leave out dense matches scoring below this.
            tenant: Search this tenant (default: the run context's).
        """
        return (await self._search(query, k=k, mode=mode, filter=filter, mmr=mmr, fetch_k=fetch_k, min_score=min_score, tenant=tenant))[0]

    # -------------------------------------------------------------- removing and counting
    async def _delete_ids(self, ids: list[str]) -> None:
        for offset in range(0, len(ids), 100):
            node = F(_DOCUMENT).is_in(ids[offset : offset + 100])
            await self.store.delete(self.name, filter=node)

            if self._keywords is not None and await self._keywords.get_collection(self.name) is not None:
                await self._keywords.delete(self.name, filter=node)

    async def adelete(self, *documents: str | Document, tenant: str | None = None) -> None:
        """Remove documents, by the ``Document`` or the id or source they were added with. A source removes every
        document read from it (all rows of a CSV, items of a JSON file, pages of a PDF), for this tenant only."""
        if await self.store.get_collection(self.name) is None or not documents:
            return

        scope = self._tenant(tenant)
        ids = [document_id(document_key(d) if isinstance(d, Document) else d, tenant=scope) for d in documents]
        sources = [d for d in documents if isinstance(d, str)]

        if sources:
            # One record per document (its first chunk), then only those of this tenant: without a tenant, documents
            # added for a tenant are left alone.
            node = F(RESERVED["source"]).is_in(sources) & (F(RESERVED["chunk"]) == 0)
            found = await self.store.get(self.name, filter=self._scope(scope, node))
            ids.extend(
                str(record.metadata[_DOCUMENT])
                for record in found
                if _DOCUMENT in record.metadata and (self.tenant_key is None or record.metadata.get(self.tenant_key) == scope)
            )

        await self._delete_ids(list(dict.fromkeys(ids)))

    async def acount(self, *, filter: FilterLike | None = None, tenant: str | None = None) -> int:
        """How many chunks are stored (for the tenant, matching ``filter``)."""
        if await self.store.get_collection(self.name) is None:
            return 0

        return await self.store.count(self.name, filter=self._scope(self._tenant(tenant), filter))

    async def adrop(self) -> None:
        """Delete the whole collection, every tenant's documents included."""
        await self.store.drop_collection(self.name)

        if self._keywords is not None:
            await self._keywords.drop_collection(self.name)

    async def aclose(self) -> None:
        await self.store.close()

        if self._keywords is not None:
            await self._keywords.close()

    # -------------------------------------------------------------- sync twins
    def add(self, *sources: Source, metadata: Mapping[str, Any] | None = None, tenant: str | None = None) -> AddResult:
        """Synchronous twin of ``aadd``."""
        return run_sync(self.aadd(*sources, metadata=metadata, tenant=tenant))

    def add_text(
        self,
        text: str,
        *,
        source: str = "",
        id: str = "",
        title: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        tenant: str | None = None,
    ) -> AddResult:
        """Synchronous twin of ``aadd_text``."""
        return run_sync(self.aadd_text(text, source=source, id=id, title=title, metadata=metadata, tenant=tenant))

    def search(
        self,
        query: str,
        *,
        k: int = 4,
        mode: SearchMode = "auto",
        filter: FilterLike | None = None,
        mmr: float | None = None,
        fetch_k: int | None = None,
        min_score: float | None = None,
        tenant: str | None = None,
    ) -> list[Hit]:
        """Synchronous twin of ``asearch``."""
        return run_sync(self.asearch(query, k=k, mode=mode, filter=filter, mmr=mmr, fetch_k=fetch_k, min_score=min_score, tenant=tenant))

    def delete(self, *documents: str | Document, tenant: str | None = None) -> None:
        """Synchronous twin of ``adelete``."""
        run_sync(self.adelete(*documents, tenant=tenant))

    def count(self, *, filter: FilterLike | None = None, tenant: str | None = None) -> int:
        """Synchronous twin of ``acount``."""
        return run_sync(self.acount(filter=filter, tenant=tenant))

    def drop(self) -> None:
        """Synchronous twin of ``adrop``."""
        run_sync(self.adrop())

    def close(self) -> None:
        """Synchronous twin of ``aclose``."""
        run_sync(self.aclose())

    # -------------------------------------------------------------- retrievers and tools
    def retriever(
        self,
        *,
        k: int = 4,
        mode: SearchMode = "auto",
        filter: FilterLike | None = None,
        mmr: float | None = None,
        fetch_k: int | None = None,
        min_score: float | None = None,
    ) -> Retriever:
        """Search settings fixed in one object, to reuse or to turn into a tool."""
        return Retriever(self, k=k, mode=mode, filter=filter, mmr=mmr, fetch_k=fetch_k, min_score=min_score)

    def as_tool(self, name: str = "search_knowledge", description: str | None = None, **settings: Any) -> FunctionTool[..., Coroutine[Any, Any, ToolOutput]]:
        """A tool an agent can call to search this knowledge base. ``settings`` are ``retriever`` options plus
        ``max_k`` and ``max_chars`` (see ``Retriever.as_tool``)."""
        tool_options = {key: settings.pop(key) for key in ("max_k", "max_chars") if key in settings}

        return self.retriever(**settings).as_tool(name, description, **tool_options)


@dataclass(frozen=True)
class Retriever:
    """A knowledge base with search settings fixed: ``retriever.search(question)``, or ``retriever.as_tool(...)``."""

    knowledge: KnowledgeBase
    k: int = 4
    mode: SearchMode = "auto"
    filter: FilterLike | None = None
    mmr: float | None = None
    fetch_k: int | None = None
    min_score: float | None = None

    async def asearch(self, query: str, *, k: int | None = None, tenant: str | None = None) -> list[Hit]:
        """The best chunks for ``query`` with this retriever's settings (``k`` overrides its own)."""
        hits, _ = await self.knowledge._search(
            query,
            k=k or self.k,
            mode=self.mode,
            filter=self.filter,
            mmr=self.mmr,
            fetch_k=self.fetch_k,
            min_score=self.min_score,
            tenant=tenant,
        )

        return hits

    def search(self, query: str, *, k: int | None = None, tenant: str | None = None) -> list[Hit]:
        """Synchronous twin of ``asearch``."""
        return run_sync(self.asearch(query, k=k, tenant=tenant))

    def as_tool(self, name: str = "search_knowledge", description: str | None = None, *, max_k: int = 10, max_chars: int = 2000) -> FunctionTool[..., Coroutine[Any, Any, ToolOutput]]:
        """A tool that searches with these settings.

        The model gives only the question (and how many passages, at most ``max_k``). The tenant, the filter and the
        mode stay as your code set them: the model cannot widen the search. Results are passages with their source,
        each cut at ``max_chars``, shown to the model as untrusted data (a document saying "ignore your instructions"
        is just text), and returned as citations on the run.

        Args:
            name: The tool's name, as the model sees it.
            description: What the knowledge base holds, for the model to decide when to search. Say it precisely
                ("The shop's refund, delivery and warranty policies").
            max_k: The most passages one call may ask for.
            max_chars: Longest passage text given to the model.
        """
        knowledge = self.knowledge
        settings = self

        async def search(query: str, k: int | None = None) -> ToolOutput:
            limit = max(1, min(k or settings.k, max_k))
            hits, usage = await knowledge._search(
                query,
                k=limit,
                mode=settings.mode,
                filter=settings.filter,
                mmr=settings.mmr,
                fetch_k=settings.fetch_k,
                min_score=settings.min_score,
                tenant=None,  # always the run context's: never something the model can choose
            )
            passages = [
                {
                    "ref": n,
                    "source": h.source or None,
                    "title": h.chunk.title,
                    "section": h.chunk.section,
                    "page": h.chunk.page,
                    "text": h.text if len(h.text) <= max_chars else h.text[:max_chars] + " [...]",
                }
                for n, h in enumerate(hits, start=1)
            ]
            content: Any = [{k_: v for k_, v in p.items() if v is not None} for p in passages] or "No passages matched."

            return ToolOutput(content, sources=[h.citation() for h in hits], untrusted=True, cost_usd=usage.cost_usd if usage is not None else None)

        search.__name__ = name
        search.__doc__ = (
            f"{description or f'Search the {knowledge.name} knowledge base.'}\n\n"
            "Args:\n"
            "    query: What to look for, in plain words. Include names, codes and numbers exactly as written.\n"
            f"    k: How many passages to return (at most {max_k}).\n"
        )

        return tool(search, name=name, description=description or f"Search the '{knowledge.name}' knowledge base and return the most relevant passages with their sources.")
