"""Vector stores against real servers. Skipped unless you say where they are:

    # Qdrant: Docker (docker run -p 6333:6333 qdrant/qdrant) or Qdrant Cloud
    OQTEST_QDRANT_URL=http://localhost:6333
    OQTEST_QDRANT_URL=https://xyz.cloud.qdrant.io   QDRANT_API_KEY=...

    # A Chroma server: `chroma run --port 8000`, or Docker (docker run -p 8000:8000 chromadb/chroma)
    OQTEST_CHROMA_HOST=localhost   OQTEST_CHROMA_PORT=8000   [OQTEST_CHROMA_SSL=1]   [OQTEST_CHROMA_TOKEN=...]

    # Chroma Cloud (Chroma's own variables)
    OQTEST_CHROMA_CLOUD=1   CHROMA_API_KEY=...   [CHROMA_TENANT=...]   [CHROMA_DATABASE=...]

    # Optional: a real embedding model for the knowledge-base checks (default: offline word hashing)
    OQTEST_EMBEDDER=openai:text-embedding-3-small

    PYTHONIOENCODING=utf8 python -m pytest -v tests/integration/test_vector_stores_live.py

Every collection made here is named ``oq-live-...`` or ``oq-conformance-...`` and dropped at the end, also on failure.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from orqestra.core.context import RunContext
from orqestra.knowledge import F, HashingEmbedder, KnowledgeBase, split
from orqestra.knowledge.stores import SQLiteStore, VectorRecord, VectorStore
from orqestra.knowledge.testing import check_vector_store

QDRANT_URL = os.environ.get("OQTEST_QDRANT_URL")
CHROMA_HOST = os.environ.get("OQTEST_CHROMA_HOST")
CHROMA_CLOUD = os.environ.get("OQTEST_CHROMA_CLOUD") == "1"
EMBEDDER = os.environ.get("OQTEST_EMBEDDER")

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::UserWarning")
needs_qdrant = pytest.mark.skipif(not QDRANT_URL, reason="set OQTEST_QDRANT_URL")
needs_chroma = pytest.mark.skipif(not CHROMA_HOST, reason="set OQTEST_CHROMA_HOST")
needs_chroma_cloud = pytest.mark.skipif(not CHROMA_CLOUD, reason="set OQTEST_CHROMA_CLOUD=1 and CHROMA_API_KEY")


def _qdrant(**options: Any) -> VectorStore:
    from orqestra.knowledge.stores import QdrantStore

    return QdrantStore(url=QDRANT_URL, api_key=os.environ.get("OQTEST_QDRANT_API_KEY") or None, **options)


def _chroma(**options: Any) -> VectorStore:
    from orqestra.knowledge.stores import ChromaStore

    token = os.environ.get("OQTEST_CHROMA_TOKEN")

    return ChromaStore(
        host=CHROMA_HOST,
        port=int(os.environ.get("OQTEST_CHROMA_PORT", "8000")),
        ssl=os.environ.get("OQTEST_CHROMA_SSL") == "1",
        headers={"Authorization": f"Bearer {token}"} if token else None,
        **options,
    )


def _chroma_cloud(**options: Any) -> VectorStore:
    from orqestra.knowledge.stores import ChromaStore

    return ChromaStore.cloud(**options)


# ------------------------------------------------------------------ the shared knowledge-base check
DOCS = {
    "policies/refunds.md": "# Refunds\n\nDamaged items are replaced free of charge within 14 days.\n\n## Codes\n\nOrder ORD-1001 shipped from Kano.",
    "policies/hours-yo.md": "# Ọjà\n\nỌjà wa ṣí ní agogo mẹ́jọ àárọ̀.",
    "policies/delivery.md": "# Delivery\n\nDelivery inside Lagos takes two days; outside Lagos, five.",
}


async def _knowledge_base_round_trip(store: VectorStore, keyword_index: VectorStore | None = None) -> None:
    """Add for two tenants, re-add (nothing paid twice), search every way, filter, delete one tenant's copy."""
    name = f"oq-live-{uuid.uuid4().hex[:8]}"
    kb = KnowledgeBase(
        name,
        embedder=EMBEDDER or HashingEmbedder(),
        store=store,
        split=split.by_heading(600),
        keyword_index=keyword_index,
        indexes={"lang": "keyword"},
    )

    try:
        for tenant in ("shop-a", "shop-b"):
            for source, text in DOCS.items():
                await kb.aadd_text(text, source=source, metadata={"lang": "yo" if "-yo" in source else "en"}, tenant=tenant)

        again = await kb.aadd_text(DOCS["policies/refunds.md"], source="policies/refunds.md", metadata={"lang": "en"}, tenant="shop-a")
        assert (again.documents, again.unchanged) == (0, 1), "re-adding an unchanged document embeds nothing"
        per_tenant = await kb.acount(tenant="shop-a")
        assert await kb.acount() == 2 * per_tenant

        for mode in ("dense", "keyword", "hybrid"):
            hits = await kb.asearch("ORD-1001 damaged items", mode=mode, tenant="shop-a", k=3)  # type: ignore[arg-type]
            assert hits, f"{mode} search found nothing"
            assert hits[0].source == "policies/refunds.md", f"{mode}: {[h.source for h in hits]}"
            assert all(h.metadata.get("tenant") == "shop-a" for h in hits), "a search saw another tenant's documents"

        yoruba = await kb.asearch("ọjà", mode="keyword", filter=F("lang") == "yo", tenant="shop-b")
        assert [h.source for h in yoruba] == ["policies/hours-yo.md"]

        with RunContext(attributes={"tenant": "shop-b"}).activate():
            assert all(h.metadata.get("tenant") == "shop-b" for h in await kb.asearch("delivery", k=5))

        await kb.adelete("policies/refunds.md", tenant="shop-a")
        assert await kb.acount(tenant="shop-a") < per_tenant
        assert await kb.acount(tenant="shop-b") == per_tenant, "deleting shop-a's copy touched shop-b's"
    finally:
        await kb.adrop()
        await kb.aclose()


async def _strict_mode_filters(store: Any) -> None:
    """Qdrant with strict mode on (Qdrant Cloud's default): filters on unindexed fields still work."""
    from qdrant_client import models

    name = f"oq-live-{uuid.uuid4().hex[:8]}"

    try:
        await store.create_collection(name, dimension=2)
        await store.client.update_collection(
            name, strict_mode_config=models.StrictModeConfig(enabled=True, unindexed_filtering_retrieve=False, unindexed_filtering_update=False)
        )
        await store.upsert(name, [VectorRecord("a", [1.0, 0.0], "rice", {"lang": "yo", "year": 2024, "draft": True}), VectorRecord("b", [0.0, 1.0], "beans", {"lang": "en", "year": 2020})])

        for condition in (F("lang") == "yo", F("year") >= 2021, F("draft") == True, F("lang").is_in(["yo", "ha"])):
            assert [m.record.id for m in await store.search(name, [1.0, 0.0], k=5, filter=condition)] == ["a"]

        await store.delete(name, filter=F("lang") == "en")
        assert await store.count(name) == 1
    finally:
        await store.drop_collection(name)
        await store.close()


# ------------------------------------------------------------------ Qdrant
@needs_qdrant
async def test_qdrant_answers_and_reports_its_version() -> None:
    store = _qdrant()
    report = await store.health()  # type: ignore[attr-defined]
    await store.close()

    assert report["version"]


@needs_qdrant
@pytest.mark.parametrize("keyword", ["auto", "sparse", None])
async def test_qdrant_passes_the_conformance_kit(keyword: str | None) -> None:
    await check_vector_store(lambda: _qdrant(keyword=keyword))


@needs_qdrant
async def test_qdrant_passes_over_grpc() -> None:
    await check_vector_store(lambda: _qdrant(prefer_grpc=True))


@needs_qdrant
async def test_qdrant_filters_with_strict_mode_on() -> None:
    await _strict_mode_filters(_qdrant())


@needs_qdrant
@pytest.mark.parametrize("keyword", ["auto", "sparse"])
async def test_a_knowledge_base_works_end_to_end_on_qdrant(keyword: str) -> None:
    await _knowledge_base_round_trip(_qdrant(keyword=keyword))


# ------------------------------------------------------------------ a Chroma server
@needs_chroma
async def test_the_chroma_server_answers() -> None:
    report = await _chroma().health()  # type: ignore[attr-defined]

    assert report["version"]


@needs_chroma
async def test_the_chroma_server_passes_the_conformance_kit() -> None:
    await check_vector_store(_chroma)


@needs_chroma
async def test_a_knowledge_base_works_end_to_end_on_the_chroma_server(tmp_path: Path) -> None:
    await _knowledge_base_round_trip(_chroma(), keyword_index=SQLiteStore(tmp_path / "keywords.db"))


@needs_chroma
async def test_the_chroma_server_keeps_databases_apart() -> None:
    database = f"oq-live-{uuid.uuid4().hex[:8]}"
    own = _chroma(database=database, create_database=True)
    name = f"oq-live-{uuid.uuid4().hex[:8]}"

    try:
        await own.create_collection(name, dimension=2)
        assert name not in await _chroma().list_collections()
    finally:
        await own.drop_collection(name)


# ------------------------------------------------------------------ Chroma Cloud
@needs_chroma_cloud
async def test_chroma_cloud_answers() -> None:
    report = await _chroma_cloud().health()  # type: ignore[attr-defined]

    assert report["where"] == "Chroma Cloud"


@needs_chroma_cloud
@pytest.mark.parametrize("keyword", ["native", None])
async def test_chroma_cloud_passes_the_conformance_kit(keyword: str | None) -> None:
    await check_vector_store(lambda: _chroma_cloud(keyword=keyword))


@needs_chroma_cloud
async def test_a_knowledge_base_works_end_to_end_on_chroma_cloud() -> None:
    await _knowledge_base_round_trip(_chroma_cloud())


def test_the_live_checks_name_every_switch() -> None:
    """The module docs list every variable this file reads (so nobody has to read the code to run it)."""
    source = Path(__file__).read_text(encoding="utf-8")
    documented = source.split('"""')[1]
    used: Callable[[str], bool] = lambda name: f'"{name}"' in source

    for name in ("OQTEST_QDRANT_URL", "OQTEST_CHROMA_HOST", "OQTEST_CHROMA_PORT", "OQTEST_CHROMA_SSL", "OQTEST_CHROMA_TOKEN", "OQTEST_CHROMA_CLOUD", "OQTEST_EMBEDDER"):
        assert used(name) and name in documented
