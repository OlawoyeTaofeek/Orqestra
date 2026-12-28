"""Every vector store passes the conformance kit, keeps its data where it says it does, and is found by name."""

from __future__ import annotations

import sys
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest

from orqestra.errors import ConfigurationError, KnowledgeError, ProviderNotInstalledError, UnsupportedFilterError
from orqestra.knowledge import F, stores
from orqestra.knowledge.stores import (
    MemoryStore,
    SQLiteStore,
    VectorRecord,
    VectorStore,
    create_store,
    register_store,
    store_names,
)
from orqestra.knowledge.testing import FILTER_CASES, check_vector_store

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::UserWarning")


def _faiss(path: Path | None) -> VectorStore:
    pytest.importorskip("faiss")
    from orqestra.knowledge.stores import FaissStore

    return FaissStore(path)


def _qdrant(path: Path | None, **options: Any) -> VectorStore:
    pytest.importorskip("qdrant_client")
    from orqestra.knowledge.stores import QdrantStore

    return QdrantStore(path=path, **options) if path else QdrantStore(**options)


def _chroma(path: Path | None) -> VectorStore:
    pytest.importorskip("chromadb")
    from orqestra.knowledge.stores import ChromaStore

    return ChromaStore(path=path) if path else ChromaStore()


MAKERS: dict[str, Callable[[Path | None], VectorStore]] = {
    "memory": lambda path: MemoryStore(),
    "sqlite": lambda path: SQLiteStore((path or Path(".")) / "kb.db"),
    "faiss": _faiss,
    "qdrant": _qdrant,
    "qdrant-sparse": lambda path: _qdrant(path, keyword="sparse"),
    "qdrant-no-keyword": lambda path: _qdrant(path, keyword=None),
    "chroma": _chroma,
}


@pytest.mark.parametrize("name", list(MAKERS))
async def test_every_store_passes_the_conformance_kit(name: str, tmp_path: Path) -> None:
    await check_vector_store(lambda: MAKERS[name](tmp_path / name))


@pytest.mark.parametrize("name", ["faiss", "qdrant", "qdrant-sparse", "qdrant-no-keyword", "chroma"])
async def test_every_store_passes_in_memory_too(name: str) -> None:
    await check_vector_store(lambda: MAKERS[name](None))


@pytest.mark.parametrize("name", ["sqlite", "faiss", "qdrant", "chroma"])
async def test_saved_stores_keep_their_data_after_reopening(name: str, tmp_path: Path) -> None:
    first = MAKERS[name](tmp_path / name)
    assert first.capabilities.persistent
    await first.create_collection("kept", dimension=3, metric="dot", metadata={"embedder": "m"})
    await first.upsert("kept", [VectorRecord("one", [1.0, 0.0, 0.0], "first text", {"lang": "yo", "n": 2})])
    await first.close()

    if name == "qdrant":  # local mode allows one client per folder at a time
        del first

    second = MAKERS[name](tmp_path / name)
    info = await second.get_collection("kept")
    assert info is not None and (info.dimension, info.metric, info.metadata.get("embedder")) == (3, "dot", "m")
    [record] = await second.get("kept", ["one"])
    assert (record.text, dict(record.metadata)) == ("first text", {"lang": "yo", "n": 2})
    [match] = await second.search("kept", [1.0, 0.0, 0.0], k=1)
    assert match.record.id == "one"
    await second.close()


def test_memory_stores_say_they_keep_nothing() -> None:
    assert not MemoryStore().capabilities.persistent
    assert not _faiss(None).capabilities.persistent


def test_an_in_memory_sqlite_file_is_refused_with_advice() -> None:
    with pytest.raises(ValueError, match="MemoryStore"):
        SQLiteStore(":memory:")


async def test_chroma_refuses_not_before_any_call() -> None:
    store = _chroma(None)
    await store.create_collection("negation", dimension=2)

    with pytest.raises(UnsupportedFilterError, match="not"):
        await store.get("negation", filter=~(F("lang") == "en"))

    assert "not" not in store.capabilities.filters
    assert all(op in store.capabilities.filters for op in ("eq", "ne", "in", "nin", "and", "or", "gte"))


async def test_stores_without_keyword_ranking_say_so() -> None:
    for name in ("faiss", "qdrant-no-keyword", "chroma"):
        store = MAKERS[name](None)
        assert not store.capabilities.keyword
        await store.create_collection("words", dimension=2)

        with pytest.raises(KnowledgeError, match="keyword.index"):
            await store.keyword_search("words", "hello", k=1)


@pytest.mark.parametrize("bad", ["ab", "-starts-with-dash", "has space", "dots.are.out", "x" * 64, "ọjà"])
async def test_collection_names_follow_one_rule_everywhere(bad: str) -> None:
    with pytest.raises(ValueError, match="Collection name"):
        await MemoryStore().create_collection(bad, dimension=2)


async def test_qdrant_accepts_any_id_and_gives_it_back(tmp_path: Path) -> None:
    store = _qdrant(None)
    await store.create_collection("ids", dimension=2)
    await store.upsert("ids", [VectorRecord("not-a-uuid/with:chars", [1.0, 0.0], "x", {})])

    [record] = await store.get("ids", ["not-a-uuid/with:chars"])
    assert record.id == "not-a-uuid/with:chars"
    await store.delete("ids", ["not-a-uuid/with:chars"])
    assert await store.count("ids") == 0


async def test_chroma_upsert_replaces_metadata_instead_of_merging() -> None:
    store = _chroma(None)
    await store.create_collection("replace", dimension=2)
    await store.upsert("replace", [VectorRecord("a", [1.0, 0.0], "old", {"lang": "en", "year": 2020})])
    await store.upsert("replace", [VectorRecord("a", [1.0, 0.0], "new", {"lang": "fr"})])

    [record] = await store.get("replace", ["a"])
    assert dict(record.metadata) == {"lang": "fr"}  # Chroma alone would have kept year=2020


def test_the_filter_cases_cover_every_operator() -> None:
    from orqestra.knowledge.filters import ALL_OPERATORS, operators_in

    used = set().union(*(operators_in(node) for _, node in FILTER_CASES))
    assert used == set(ALL_OPERATORS)


async def test_a_broken_store_fails_the_kit_with_the_rule_named() -> None:
    class ForgetsMetadata(MemoryStore):
        async def get(self, collection: str, ids: Any = None, **kwargs: Any) -> list[VectorRecord]:
            return [VectorRecord(r.id, r.vector, r.text, {}) for r in await super().get(collection, ids, **kwargs)]

    with pytest.raises(AssertionError, match="metadata unchanged"):
        await check_vector_store(ForgetsMetadata)


# ------------------------------------------------------------------ by name and plugins
def test_built_in_stores_by_name(tmp_path: Path) -> None:
    assert {"memory", "sqlite", "faiss", "qdrant", "chroma"} <= set(store_names())
    assert isinstance(create_store("memory"), MemoryStore)
    assert isinstance(create_store("SQLite", path=tmp_path / "x.db"), SQLiteStore)


def test_an_unknown_store_lists_the_ones_that_exist() -> None:
    with pytest.raises(ConfigurationError, match="Available: .*memory"):
        create_store("pinecone-but-misspelt")


def test_register_store_and_refuse_a_clash() -> None:
    register_store("mine", MemoryStore)

    try:
        assert isinstance(create_store("mine"), MemoryStore)

        with pytest.raises(ValueError, match="already exists"):
            register_store("mine", MemoryStore)

        with pytest.raises(ValueError, match="already exists"):
            register_store("sqlite", MemoryStore)
    finally:
        stores._registered.pop("mine", None)


def test_an_installed_plugin_is_found_by_its_entry_point(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = metadata.EntryPoint(name="weaviate", value="orqestra.knowledge.stores.memory:MemoryStore", group=stores.ENTRY_POINT_GROUP)

    def entry_points(*, group: str) -> list[metadata.EntryPoint]:
        return [plugin] if group == stores.ENTRY_POINT_GROUP else []

    monkeypatch.setattr(metadata, "entry_points", entry_points)

    assert "weaviate" in store_names()
    assert isinstance(create_store("weaviate"), MemoryStore)


@pytest.mark.parametrize(("name", "module", "extra"), [("qdrant", "qdrant_client", "qdrant"), ("chroma", "chromadb", "chroma"), ("faiss", "faiss", "faiss")])
def test_a_missing_extra_names_the_install_line(name: str, module: str, extra: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, module, None)  # makes `import module` fail

    with pytest.raises(ProviderNotInstalledError, match=f'pip install "orqestra\\[{extra}\\]"'):
        create_store(name)


def test_heavy_libraries_load_only_when_their_store_is_used() -> None:
    import subprocess

    code = "import orqestra, sys; print([m for m in ('chromadb', 'qdrant_client', 'faiss') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()

    assert out == "[]"
