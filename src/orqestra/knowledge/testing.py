"""The conformance kit: one check that a vector store behaves the way Orqestra's knowledge base relies on.

    from orqestra.knowledge.testing import check_vector_store

    async def test_my_store_follows_the_rules():
        await check_vector_store(lambda: MyStore(...))

``make_store`` is called once and must return an empty store (or one whose test collections may be dropped). The
check creates collections named ``oq-conformance-*``, drops them at the end, and raises ``AssertionError`` naming the
first rule broken. Every built-in store passes it; a community store should pass it before it is published.

What it checks: collections (create, re-create, size mismatch, drop), upsert and replace, get by id and by filter,
count, delete by id, by filter and by both, nearest-neighbour order and scores for each metric the store supports,
returned vectors, every filter operator against the reference rules in ``orqestra.knowledge.filters`` (including
missing fields and ``True`` versus ``1``), refusal of operators the store does not list, keyword search when the
store offers it, and text in other scripts and with diacritics.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Awaitable, Callable
from typing import Any

from orqestra.core.errors import EmbeddingMismatchError, KnowledgeError, UnsupportedFilterError
from orqestra.knowledge.filters import F, Filter, matches, operators_in
from orqestra.knowledge.stores.base import Metric, VectorRecord, VectorStore, score

__all__ = ["FILTER_CASES", "check_vector_store"]

_RECORDS: list[tuple[str, list[float], str, dict[str, Any]]] = [
    ("a", [1.0, 0.0, 0.0, 0.0], "Rice costs 85000 naira at the Lagos market", {"lang": "en", "year": 2020, "draft": False, "price": 85000.0, "kind": "price"}),
    ("b", [0.9, 0.1, 0.0, 0.0], "Ọjà Ọ̀yìnbó: ìrẹsì wà ní ọjà", {"lang": "yo", "year": 2021, "draft": True, "kind": "note"}),
    ("c", [0.0, 1.0, 0.0, 0.0], "Refunds are accepted within 14 days of delivery", {"lang": "en", "year": 2024, "kind": "policy", "n": 1}),
    ("d", [0.0, 0.0, 1.0, 0.0], "Order ORD-1001 shipped from Kano", {"lang": "ha", "year": 2024, "flag": True, "kind": "order"}),
    ("e", [0.0, 0.0, 0.0, 1.0], "Mpesa payments settle the same day", {"lang": "sw", "n": 2}),
    ("f", [0.5, 0.5, 0.5, 0.5], "General shop information and opening hours", {}),
]

#: Every filter the kit runs, with the rule each one tests.
FILTER_CASES: list[tuple[str, Filter]] = [
    ("eq on text", F("lang") == "en"),
    ("eq on a number", F("year") == 2024),
    ("int equals float", F("price") == 85000),
    ("eq True does not match 1", F("flag") == True),
    ("eq 1 does not match True", F("n") == 1),
    ("eq False", F("draft") == False),
    ("ne matches records without the field", F("lang") != "en"),
    ("ne on a missing field matches all", F("absent") != "x"),
    ("gt", F("year") > 2020),
    ("gte", F("year") >= 2021),
    ("lt", F("year") < 2024),
    ("lte", F("year") <= 2021),
    ("range never matches text or booleans", F("lang") > 0),
    ("in", F("lang").is_in(["yo", "ha"])),
    ("in mixes types strictly", F("n").is_in([1, True])),
    ("nin matches records without the field", F("lang").not_in(["en", "yo"])),
    ("and", (F("lang") == "en") & (F("year") >= 2024)),
    ("or", (F("lang") == "yo") | (F("kind") == "order")),
    ("nested", ((F("lang") == "en") | (F("lang") == "ha")) & (F("year") > 2020)),
    ("not eq", ~(F("lang") == "en")),
    ("not range includes missing fields", ~(F("year") > 2020)),
    ("not and", ~((F("lang") == "en") & (F("year") == 2024))),
    ("not or", ~((F("lang") == "en") | (F("lang") == "yo"))),
    ("double not", ~~(F("kind") == "policy")),
]


def _check(condition: bool, rule: str) -> None:
    if not condition:
        raise AssertionError(f"Vector store conformance: {rule}")


async def _make(make_store: Callable[[], VectorStore | Awaitable[VectorStore]]) -> VectorStore:
    store = make_store()

    return await store if inspect.isawaitable(store) else store


async def check_vector_store(make_store: Callable[[], VectorStore | Awaitable[VectorStore]]) -> None:
    """Check that a vector store follows every rule of the ``VectorStore`` interface.

    Run it in your test suite when you write a store for a new database. It creates collections whose names start
    with ``oq-conformance``, removes them afterwards and closes the store.

    Args:
        make_store: Returns a new store, or an awaitable giving one.

    Raises:
        AssertionError: The first rule broken, described in the message.

    Example:
        ```python
        from orqestra.knowledge.stores import MemoryStore
        from orqestra.knowledge.testing import check_vector_store

        await check_vector_store(MemoryStore)
        ```
    """
    store = await _make(make_store)

    try:
        await _collections(store)
        await _records(store)
        await _filters(store)
        await _metrics(store)

        if store.capabilities.keyword:
            await _keyword(store)
        else:
            await _no_keyword(store)
    finally:
        for name in await store.list_collections():
            if name.startswith("oq-conformance"):
                await store.drop_collection(name)

        await store.close()


async def _fill(store: VectorStore, name: str, metric: Metric = "cosine") -> None:
    await store.create_collection(name, dimension=4, metric=metric, metadata={"embedder": "conformance"})
    await store.upsert(name, [VectorRecord(i, v, t, m) for i, v, t, m in _RECORDS])


async def _collections(store: VectorStore) -> None:
    name = "oq-conformance-collections"
    info = await store.create_collection(name, dimension=4, metric="cosine", metadata={"embedder": "model-a"})
    _check((info.name, info.dimension, info.metric) == (name, 4, "cosine"), "create_collection returns the collection's settings")

    again = await store.create_collection(name, dimension=4, metric="cosine", metadata={"embedder": "model-a"})
    _check(again.dimension == 4, "creating an existing collection with the same settings returns it")

    found = await store.get_collection(name)
    _check(found is not None and found.metadata.get("embedder") == "model-a", "get_collection returns the metadata given at creation")
    _check(name in await store.list_collections(), "list_collections includes a new collection")
    _check(await store.get_collection("oq-conformance-missing") is None, "get_collection returns None for an unknown name")

    try:
        await store.create_collection(name, dimension=8, metric="cosine")
    except EmbeddingMismatchError:
        pass
    else:
        raise AssertionError("Vector store conformance: re-creating a collection with another dimension raises EmbeddingMismatchError")

    try:
        await store.upsert(name, [VectorRecord("x", [1.0, 2.0], "wrong size", {})])
    except KnowledgeError:
        pass
    else:
        raise AssertionError("Vector store conformance: a vector of the wrong size is refused with KnowledgeError")

    await store.drop_collection(name)
    _check(await store.get_collection(name) is None, "drop_collection removes the collection")
    await store.drop_collection(name)  # dropping twice is not an error


async def _records(store: VectorStore) -> None:
    name = "oq-conformance-records"
    await _fill(store, name)
    _check(await store.count(name) == len(_RECORDS), "count returns the number of records")

    got = await store.get(name, ["c", "a", "missing"])
    _check(sorted(r.id for r in got) == ["a", "c"], "get by ids returns the ids that exist and skips the rest")
    record = next(r for r in got if r.id == "a")
    _check(record.text == _RECORDS[0][2], "get returns the text unchanged")
    _check(dict(record.metadata) == _RECORDS[0][3], "get returns the metadata unchanged (types included)")
    _check(record.vector is None, "get leaves vectors out unless include_vectors=True")

    with_vectors = await store.get(name, ["a"], include_vectors=True)
    _check(with_vectors[0].vector is not None and all(math.isclose(x, y, abs_tol=1e-5) for x, y in zip(with_vectors[0].vector, _RECORDS[0][1], strict=True)), "include_vectors=True returns the stored vector")

    yoruba = await store.get(name, ["b"])
    _check(yoruba[0].text == _RECORDS[1][2], "text with diacritics and other scripts comes back exactly")

    limited = await store.get(name, filter=F("lang") == "en", limit=1)
    _check(len(limited) == 1, "get with a filter respects limit")

    await store.upsert(name, [VectorRecord("a", [1.0, 0.0, 0.0, 0.0], "replaced", {"lang": "fr"})])
    replaced = await store.get(name, ["a"])
    _check(replaced[0].text == "replaced" and dict(replaced[0].metadata) == {"lang": "fr"}, "upsert with an existing id replaces the record")
    _check(await store.count(name) == len(_RECORDS), "upsert with an existing id does not add a record")

    hits = await store.search(name, [1.0, 0.0, 0.0, 0.0], k=2)
    _check([h.record.id for h in hits] == ["a", "b"], "search returns the nearest records first")
    _check(hits[0].score >= hits[1].score, "search scores go down with rank")
    _check(math.isclose(hits[0].score, 1.0, abs_tol=1e-4), "a cosine score of an identical vector is 1")
    _check(hits[0].record.vector is None, "search leaves vectors out unless include_vectors=True")

    filtered = await store.search(name, [1.0, 0.0, 0.0, 0.0], k=10, filter=F("lang") == "en")
    _check([h.record.id for h in filtered] == ["c"], "search applies the filter before choosing the nearest")

    _check(len(await store.search(name, [0.1, 0.2, 0.3, 0.4], k=100)) == len(_RECORDS), "k larger than the collection returns everything")

    await store.delete(name, ["e"])
    _check(await store.count(name) == len(_RECORDS) - 1, "delete by ids removes them")

    await store.delete(name, filter=F("lang") == "ha")
    _check(not await store.get(name, ["d"]), "delete by filter removes the matching records")

    await store.delete(name, ["b", "c"], filter=F("lang") == "yo")
    remaining = {r.id for r in await store.get(name)}
    _check("b" not in remaining and "c" in remaining, "delete with ids and a filter removes only listed ids that pass the filter")

    await store.drop_collection(name)


async def _filters(store: VectorStore) -> None:
    name = "oq-conformance-filters"
    await _fill(store, name)
    supported = set(store.capabilities.filters)

    for label, node in FILTER_CASES:
        expected = sorted(i for i, _, _, m in _RECORDS if matches(node, m))

        if not operators_in(node) <= supported:
            try:
                await store.get(name, filter=node)
            except UnsupportedFilterError:
                continue

            raise AssertionError(f"Vector store conformance: a filter using an operator the store does not list is refused ({label})")

        got = sorted(r.id for r in await store.get(name, filter=node))
        _check(got == expected, f"filter '{label}' returns {expected}, not {got}")
        _check(await store.count(name, filter=node) == len(expected), f"count with filter '{label}' agrees with get")

        searched = sorted(m.record.id for m in await store.search(name, [0.5, 0.5, 0.5, 0.5], k=len(_RECORDS), filter=node))
        _check(searched == expected, f"search with filter '{label}' returns {expected}, not {searched}")

    await store.drop_collection(name)


async def _metrics(store: VectorStore) -> None:
    query = [0.6, 0.8, 0.0, 0.0]

    for metric in ("cosine", "dot", "euclidean"):
        if metric not in store.capabilities.metrics:
            continue

        name = f"oq-conformance-{metric}"
        await _fill(store, name, metric)
        hits = await store.search(name, query, k=len(_RECORDS))
        expected = sorted(((i, score(metric, query, v)) for i, v, _, _ in _RECORDS), key=lambda p: (-p[1], p[0]))

        _check([h.record.id for h in hits][:3] == [i for i, _ in expected][:3], f"{metric} search ranks records by {metric}")

        for hit in hits:
            want = dict(expected)[hit.record.id]
            _check(math.isclose(hit.score, want, rel_tol=1e-3, abs_tol=1e-3), f"{metric} score of '{hit.record.id}' is {want:.4f} (higher is better), not {hit.score:.4f}")

        await store.drop_collection(name)


async def _keyword(store: VectorStore) -> None:
    name = "oq-conformance-keyword"
    await _fill(store, name)

    hits = await store.keyword_search(name, "refunds delivery", k=3)
    _check(bool(hits) and hits[0].record.id == "c", "keyword search ranks the record with the query's words first")
    _check(all(h.score > 0 for h in hits), "keyword scores are positive (higher is better)")

    code = await store.keyword_search(name, "ORD-1001", k=3)
    _check(bool(code) and code[0].record.id == "d", "keyword search finds exact codes")

    yoruba = await store.keyword_search(name, "ọjà", k=3)
    _check(bool(yoruba) and yoruba[0].record.id == "b", "keyword search matches words with diacritics")

    filtered = await store.keyword_search(name, "naira refunds", k=5, filter=F("lang") == "en")
    _check({h.record.id for h in filtered} == {"a", "c"}, "keyword search applies the filter")

    _check(await store.keyword_search(name, "zzzz-nothing", k=3) == [], "keyword search with no matching word returns nothing")

    await store.drop_collection(name)


async def _no_keyword(store: VectorStore) -> None:
    name = "oq-conformance-keyword"
    await _fill(store, name)

    try:
        await store.keyword_search(name, "refunds", k=3)
    except KnowledgeError:
        pass
    else:
        raise AssertionError("Vector store conformance: a store without keyword capability raises KnowledgeError from keyword_search")

    await store.drop_collection(name)
