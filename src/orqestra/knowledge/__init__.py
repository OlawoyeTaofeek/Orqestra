"""Knowledge: documents an application or agent can search, by meaning and by words (retrieval, "RAG").

    import orqestra as oq
    from orqestra.knowledge import KnowledgeBase, F

    kb = KnowledgeBase("shop-docs", embedder="openai:text-embedding-3-small")
    kb.add("docs/")                                                # text, Markdown, HTML, CSV, JSON, PDF; folders; URLs
    hits = kb.search("Can I return shoes after 10 days?", k=4)     # hybrid: meaning and words
    for hit in hits:
        print(hit.rank, hit.score, hit.source, hit.text[:80])

    agent = oq.Agent("openai:gpt-4o-mini", tools=[kb.as_tool("search_policies", "The shop's refund and delivery policies.")])

The parts, each usable on its own:

* ``KnowledgeBase`` and ``Retriever``: add, search (dense, keyword, hybrid, MMR), delete, and ``as_tool``.
* ``stores``: one ``VectorStore`` interface; ``MemoryStore`` and ``SQLiteStore`` built in, ``FaissStore``,
  ``QdrantStore`` and ``ChromaStore`` with their extras, more through plugins.
* ``split``: recursive, by sentence, by heading, Markdown, code (31 languages), token counts, semantic (topic
  changes found with embeddings), fixed windows, whole documents.
* ``load`` and ``load_url``: files, folders and web pages into ``Document`` objects.
* ``embed``: ``ModelEmbedder`` (any provider that serves embeddings), ``FunctionEmbedder`` (your own model),
  ``HashingEmbedder`` (offline, for tests).
* ``F`` and dictionaries: metadata filters that every store runs the same way.
* ``testing.check_vector_store``: the conformance kit every store passes.

Not built yet (ROADMAP Stage 6): rerankers, query rewriting, layout-aware PDF parsing, Word documents, knowledge bases in
``llm.yml``, and stores for pgvector, Pinecone, Weaviate and others (a plugin can add any of them today).
"""

from __future__ import annotations

from orqestra.knowledge import split as split
from orqestra.knowledge import stores as stores
from orqestra.knowledge.base import AddResult, KnowledgeBase, Retriever, SearchMode
from orqestra.knowledge.embed import Embedded, Embedder, FunctionEmbedder, HashingEmbedder, ModelEmbedder
from orqestra.knowledge.filters import F, Filter, FilterLike
from orqestra.knowledge.load import aload_url, iter_pdf, load, load_pdf, load_url
from orqestra.knowledge.split import Piece, Splitter
from orqestra.knowledge.stores import VectorStore, create_store, register_store
from orqestra.knowledge.types import Chunk, Document, Hit, format_hits

__all__ = [
    "AddResult",
    "Chunk",
    "Document",
    "Embedded",
    "Embedder",
    "F",
    "Filter",
    "FilterLike",
    "FunctionEmbedder",
    "HashingEmbedder",
    "Hit",
    "KnowledgeBase",
    "ModelEmbedder",
    "Piece",
    "Retriever",
    "SearchMode",
    "Splitter",
    "VectorStore",
    "aload_url",
    "create_store",
    "format_hits",
    "iter_pdf",
    "load",
    "load_pdf",
    "load_url",
    "register_store",
    "split",
    "stores",
]
