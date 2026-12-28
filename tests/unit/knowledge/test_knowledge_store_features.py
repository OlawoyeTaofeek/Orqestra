"""What the Qdrant and Chroma stores do beyond the conformance kit: native keyword ranking, payload indexes, retries,
clear errors, Chroma Cloud's limits, tenants and databases. All offline (local modes and stand-in clients)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest

from orqestra.errors import KnowledgeError, StorageConnectionError, UnsupportedFilterError
from orqestra.knowledge import F, Filter, HashingEmbedder, KnowledgeBase
from orqestra.knowledge.keyword import sparse_document, sparse_query, term_id
from orqestra.knowledge.stores import MemoryStore, SupportsIndexes, VectorRecord

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::UserWarning")


def _name(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


# ------------------------------------------------------------------ BM25 sparse vectors
def test_sparse_vectors_follow_bm25_term_weights() -> None:
    indices, values = sparse_document("rice rice beans", k1=1.2, b=0.0)

    weights = dict(zip(indices, values, strict=True))
    assert weights[term_id("rice")] == pytest.approx(2 * 2.2 / (2 + 1.2))
    assert weights[term_id("beans")] == pytest.approx(1 * 2.2 / (1 + 1.2))
    assert indices == sorted(indices)
    assert sparse_query("Rice RICE ọjà") == (sorted({term_id("rice"), term_id("ọjà")}), [1.0, 1.0])
    assert sparse_document("") == ([], [])
    assert term_id("ọjà") != term_id("oja")  # diacritics are kept


# ------------------------------------------------------------------ Qdrant
def _qdrant(**options: Any) -> Any:
    pytest.importorskip("qdrant_client")
    from orqestra.knowledge.stores import QdrantStore

    return QdrantStore(**options)


async def test_qdrant_ranks_keywords_itself_in_both_modes_and_hides_its_own_metadata() -> None:
    for keyword, expected in (("auto", "text"), ("text", "text"), ("sparse", "sparse")):
        store = _qdrant(keyword=keyword)
        assert store.capabilities.keyword
        await store.create_collection("modes", dimension=2, metadata={"embedder": "m"})
        await store.upsert("modes", [VectorRecord("a", [1.0, 0.0], "refunds within 14 days", {}), VectorRecord("b", [0.0, 1.0], "opening hours", {})])

        details = await store.client.get_collection("modes")
        assert details.config.metadata["oq_keyword"] == expected
        assert dict((await store.get_collection("modes")).metadata) == {"embedder": "m"}  # Orqestra's key is not shown
        assert [m.record.id for m in await store.keyword_search("modes", "refunds", k=5)] == ["a"]
        await store.close()


async def test_qdrant_without_keyword_says_what_to_do() -> None:
    store = _qdrant(keyword=None)
    assert not store.capabilities.keyword
    await store.create_collection("plain", dimension=2)

    with pytest.raises(KnowledgeError, match="keyword_index"):
        await store.keyword_search("plain", "words", k=1)


async def test_qdrant_works_out_the_mode_of_a_collection_made_elsewhere() -> None:
    store = _qdrant()
    m = store._models
    await store.client.create_collection(
        "outside", vectors_config=m.VectorParams(size=2, distance=m.Distance.DOT), sparse_vectors_config={"oq-bm25": m.SparseVectorParams(modifier=m.Modifier.IDF)}
    )
    info = await store.get_collection("outside")

    assert (info.dimension, info.metric) == (2, "dot")
    assert store._collections["outside"].mode == "sparse"


async def test_qdrant_chooses_sparse_on_an_older_server_and_refuses_text_there(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _qdrant()
    store._local = False

    async def old() -> tuple[int, int]:
        return (1, 15)

    monkeypatch.setattr(store, "version", old)
    await store.create_collection("older", dimension=2)
    assert store._collections["older"].mode == "sparse"

    strict = _qdrant(keyword="text")
    strict._local = False
    monkeypatch.setattr(strict, "version", old)

    with pytest.raises(KnowledgeError, match="1.20"):
        await strict.create_collection("older-text", dimension=2)


class _Refusing:
    """A stand-in for Qdrant's HTTP error."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        self.message = message
        self.status_code = status_code


class _Flaky:
    """Wraps a real client: the named method fails ``times`` times first, with ``error``."""

    def __init__(self, client: Any, method: str, error: Exception, times: int) -> None:
        self._client_object = client
        self._method = method
        self._error = error
        self.left = times
        self._client = client._client

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._client_object, name)

        if name != self._method:
            return attribute

        async def failing(*args: Any, **kwargs: Any) -> Any:
            if self.left > 0:
                self.left -= 1
                raise self._error

            return await attribute(*args, **kwargs)

        return failing


class _HttpError(Exception):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("qdrant_client")

    async def instant(seconds: float) -> None:
        return None

    monkeypatch.setattr("orqestra.knowledge.stores.qdrant.asyncio.sleep", instant)


@pytest.mark.usefixtures("no_sleep")
async def test_qdrant_retries_a_busy_server_then_gives_a_clear_error() -> None:
    store = _qdrant(retries=2)
    await store.create_collection("busy", dimension=2)
    store.client = _Flaky(store.client, "count", _HttpError("Service Unavailable", 503), times=2)
    assert await store.count("busy") == 0  # two failures, then success

    store.client = _Flaky(store.client._client_object, "count", ConnectionError("refused"), times=5)

    with pytest.raises(StorageConnectionError, match="after 3 attempts"):
        await store.count("busy")


async def test_qdrant_says_when_the_api_key_is_refused() -> None:
    store = _qdrant(retries=0)
    store.client = _Flaky(store.client, "get_collections", _HttpError("Unauthorized", 401), times=1)

    with pytest.raises(StorageConnectionError, match="API key"):
        await store.list_collections()


async def test_qdrant_creates_a_missing_index_once_and_runs_again(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _qdrant()
    await store.create_collection("strict", dimension=2)
    await store.upsert("strict", [VectorRecord("a", [1.0, 0.0], "x", {"year": 2024})])
    refusal = _HttpError('Bad request: Index required but not found for \\"year\\" of one of the following types: [float, integer].', 400)
    store.client = _Flaky(store.client, "query_points", refusal, times=1)
    created: list[tuple[str, str]] = []

    async def record(collection: str, field: str, kind: str, *, tenant: bool = False) -> None:
        created.append((field, kind))

    monkeypatch.setattr(store, "create_index", record)
    found = await store.search("strict", [1.0, 0.0], k=1, filter=F("year") == 2024)

    assert created == [("year", "float")] and [m.record.id for m in found] == ["a"]

    store.auto_index = False
    store.client.left = 1

    with pytest.raises(KnowledgeError, match=r"create_index\('strict', 'year', 'float'\)"):
        await store.search("strict", [1.0, 0.0], k=1, filter=F("year") == 2024)


async def test_qdrant_checks_index_requests() -> None:
    store = _qdrant()
    await store.create_collection("indexes", dimension=2)
    assert isinstance(store, SupportsIndexes)

    with pytest.raises(ValueError, match="kind"):
        await store.create_index("indexes", "lang", "text")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="tenant"):
        await store.create_index("indexes", "n", "integer", tenant=True)

    await store.create_index("indexes", "lang", "keyword", tenant=True)  # local mode: nothing to do, no warning


async def test_qdrant_health_reports_the_version() -> None:
    report = await _qdrant().health()

    assert report["store"] == "qdrant" and report["version"] and report["collections"] == 0


# ------------------------------------------------------------------ the knowledge base asks for indexes
class _IndexingStore(MemoryStore):
    def __init__(self) -> None:
        super().__init__()
        self.indexed: list[tuple[str, str, bool]] = []

    async def create_index(self, collection: str, field: str, kind: str, *, tenant: bool = False) -> None:
        self.indexed.append((field, kind, tenant))


async def test_a_knowledge_base_indexes_the_fields_it_filters_on() -> None:
    store = _IndexingStore()
    kb = KnowledgeBase("indexed", embedder=HashingEmbedder(), store=store, indexes={"lang": "keyword", "year": "integer"})
    await kb.aadd_text("hello", source="a", tenant="shop-1")
    await kb.aadd_text("again", source="b", tenant="shop-1")

    assert store.indexed == [("_document", "keyword", False), ("_chunk", "integer", False), ("_source", "keyword", False), ("tenant", "keyword", True), ("lang", "keyword", False), ("year", "integer", False)]


def test_a_knowledge_base_refuses_an_unknown_index_kind() -> None:
    with pytest.raises(ValueError, match="indexes"):
        KnowledgeBase("bad-index", embedder=HashingEmbedder(), store=MemoryStore(), indexes={"lang": "text"})  # type: ignore[dict-item]


# ------------------------------------------------------------------ Chroma
def _chromadb() -> Any:
    return pytest.importorskip("chromadb")


def _cloud_like() -> Any:
    """A Chroma store with Chroma Cloud's limits, on a local in-memory Chroma."""
    chromadb = _chromadb()
    from orqestra.knowledge.stores import ChromaStore

    return ChromaStore(cloud_limits=True, _make_client=chromadb.EphemeralClient)


async def test_chroma_cloud_limits_split_writes_into_batches_of_300(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _cloud_like()
    name = _name("batches")
    await store.create_collection(name, dimension=2)
    sizes: list[int] = []
    original = type(store.client.get_collection(name))

    upsert = original.upsert

    def counting(self: Any, *args: Any, **kwargs: Any) -> Any:
        sizes.append(len(kwargs["ids"]))
        return upsert(self, *args, **kwargs)

    monkeypatch.setattr(original, "upsert", counting)
    await store.upsert(name, [VectorRecord(f"r{i}", [1.0, float(i)], f"t{i}", {"n": i}) for i in range(650)])

    assert sizes == [300, 300, 50] and store.capabilities.max_batch == 300
    assert await store.count(name) == 650 and await store.count(name, filter=F("n") >= 600) == 50
    assert len(await store.get(name)) == 650  # read back in pages of 300
    await store.drop_collection(name)


async def test_chroma_cloud_limits_are_checked_before_any_call() -> None:
    store = _cloud_like()
    name = _name("limits")
    await store.create_collection(name, dimension=2)
    nine: Filter = F("a") == 1

    for n in range(8):
        nine = nine & (F(f"k{n}") == n)

    with pytest.raises(UnsupportedFilterError, match="at most 8 conditions"):
        await store.search(name, [1.0, 0.0], k=1, filter=nine)

    with pytest.raises(KnowledgeError, match="at most 300 results"):
        await store.search(name, [1.0, 0.0], k=301)

    with pytest.raises(KnowledgeError, match="16384"):
        await store.upsert(name, [VectorRecord("big", [1.0, 0.0], "x" * 16_385, {})])

    with pytest.raises(KnowledgeError, match="metadata keys"):
        await store.upsert(name, [VectorRecord("wide", [1.0, 0.0], "x", {f"k{n}": n for n in range(33)})])

    await store.drop_collection(name)


def test_chroma_counts_filter_conditions_as_chroma_cloud_does() -> None:
    _chromadb()
    from orqestra.knowledge.stores.chroma import _predicates, _where

    assert _predicates(_where(F("a") == 1)) == 1
    assert _predicates(_where((F("a") == 1) & ((F("b") == 2) | (F("c") == 3)))) == 3
    assert _predicates(_where(F("a").is_in(["x", "y", "z"]))) == 1
    assert _predicates(_where(F("a").is_in(["x", 1, True]))) == 3  # mixed types: one equality each


async def test_chroma_native_keywords_are_refused_clearly_where_chroma_cannot_rank() -> None:
    _chromadb()
    from orqestra.knowledge.stores import ChromaStore

    store = ChromaStore(keyword="native")
    assert store.capabilities.keyword

    with pytest.raises(KnowledgeError, match="cannot rank keywords"):
        await store.create_collection(_name("native"), dimension=2)


async def test_chroma_keeps_tenants_and_databases_apart(tmp_path: Path) -> None:
    _chromadb()
    from orqestra.knowledge.stores import ChromaStore

    shop = ChromaStore(path=tmp_path / "chroma", tenant="shop-tenant", database="shop-db", create_database=True)
    await shop.create_collection("kept-apart", dimension=2)
    report = await shop.health()
    assert report["database"] == "shop-db" and report["collections"] == 1

    default = ChromaStore(path=tmp_path / "chroma")
    assert "kept-apart" not in await default.list_collections()

    missing = ChromaStore(path=tmp_path / "chroma", database="nowhere")

    with pytest.raises(KnowledgeError, match="create_database=True"):
        await missing.list_collections()


def test_chroma_cloud_needs_a_key_and_recognises_a_cloud_client(monkeypatch: pytest.MonkeyPatch) -> None:
    _chromadb()
    from orqestra.knowledge.stores import ChromaStore

    monkeypatch.delenv("CHROMA_API_KEY", raising=False)

    with pytest.raises(KnowledgeError, match="CHROMA_API_KEY"):
        ChromaStore.cloud()

    class _Settings:
        chroma_server_host = "api.trychroma.com"

    class _CloudClient:
        def get_settings(self) -> _Settings:
            return _Settings()

    store = ChromaStore(client=_CloudClient())
    assert store.capabilities.max_batch == 300 and store.where == "Chroma Cloud"
    assert ChromaStore.cloud(api_key="not-a-real-key").capabilities.keyword  # no network until first use


async def test_stores_refuse_a_raw_dictionary_filter_with_advice() -> None:
    from orqestra.knowledge.filters import to_filter

    store = MemoryStore()
    await store.create_collection("items", dimension=2)
    await store.upsert("items", [VectorRecord("a", [1.0, 0.0], "a", {"n": 1})])

    with pytest.raises(UnsupportedFilterError, match="to_filter"):
        await store.search("items", [1.0, 0.0], k=1, filter={"n": 1})  # type: ignore[arg-type]

    assert [m.record.id for m in await store.search("items", [1.0, 0.0], k=1, filter=to_filter({"n": {"$gte": 1}}))] == ["a"]


async def test_delete_by_source_removes_every_document_read_from_it_for_that_tenant_only(tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "faq.json").write_text('[{"q": "refunds?", "a": "14 days"}, {"q": "delivery?", "a": "next day"}]', encoding="utf-8")
    (folder / "rows.csv").write_text("sku,name\nA,blender\nB,fridge\n", encoding="utf-8")
    (folder / "note.md").write_text("# Note\n\nKeep me.", encoding="utf-8")
    faq = (folder / "faq.json").as_posix()

    kb = KnowledgeBase("deletes", embedder=HashingEmbedder(dimensions=32), store=MemoryStore())
    await kb.aadd(folder)
    await kb.aadd(folder, tenant="lagos")
    assert await kb.acount() == 10 and await kb.acount(tenant="lagos") == 5     # without a tenant, count sees all

    await kb.adelete(faq)                       # no tenant: only the documents added without one
    assert await kb.acount() == 8
    assert await kb.acount(tenant="lagos") == 5
    assert sum(hit.source == faq for hit in await kb.asearch("refunds delivery", k=10)) == 2     # lagos's copies

    await kb.adelete(faq, (folder / "rows.csv").as_posix(), tenant="lagos")
    assert await kb.acount(tenant="lagos") == 1
    assert await kb.acount() == 4

    await kb.adelete("not-a-source")            # unknown: nothing happens
    assert await kb.acount() == 4


def test_qdrant_store_names_the_client_version_it_needs(monkeypatch: pytest.MonkeyPatch) -> None:
    from qdrant_client import models

    from orqestra.errors import ProviderNotInstalledError
    from orqestra.knowledge.stores import QdrantStore

    monkeypatch.delattr(models, "TextQuery")

    with pytest.raises(ProviderNotInstalledError, match=r"qdrant-client 1\.20 or later; .* is installed"):
        QdrantStore()


async def test_qdrant_sync_client_reaches_the_same_server_and_local_mode_says_why_not() -> None:
    from qdrant_client import QdrantClient

    from orqestra.knowledge.stores import QdrantStore

    store = QdrantStore(url="http://qdrant.invalid:6333", api_key="test-key", timeout=7)
    client = store.sync_client
    assert isinstance(client, QdrantClient)
    assert store.sync_client is client                     # made once
    assert "qdrant.invalid" in client._client.rest_uri
    await store.close()
    assert store._sync_client is None

    with pytest.raises(KnowledgeError, match="await store.client"):
        _ = QdrantStore().sync_client


async def test_qdrant_payload_is_page_content_and_nested_metadata() -> None:
    store = _qdrant()
    await store.create_collection("layout", dimension=2)
    await store.upsert("layout", [VectorRecord("a", [1.0, 0.0], "Refunds take 14 days.", {"page": 0, "lang": "en"})])

    [point] = (await store.client.scroll("layout", with_payload=True))[0]
    assert point.payload == {"page_content": "Refunds take 14 days.", "metadata": {"page": 0, "lang": "en", "_oq_id": "a"}}

    [record] = await store.get("layout", filter=F("page") == 0)
    assert (record.id, record.text, record.metadata) == ("a", "Refunds take 14 days.", {"page": 0, "lang": "en"})
    await store.close()


async def test_qdrant_still_reads_the_flat_layout_of_earlier_collections() -> None:
    from qdrant_client import models

    store = _qdrant()
    await store.client.create_collection("older", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    await store.client.update_collection("older", metadata={"oq_keyword": "none"})  # a mode and no layout
    await store.upsert("older", [VectorRecord("a", [1.0, 0.0], "old text", {"page": 3})])

    [point] = (await store.client.scroll("older", with_payload=True))[0]
    assert point.payload["_oq_text"] == "old text" and point.payload["page"] == 3

    [match] = await store.search("older", [1.0, 0.0], k=1, filter=F("page") == 3)
    assert (match.record.text, match.record.metadata) == ("old text", {"page": 3})
    await store.close()
