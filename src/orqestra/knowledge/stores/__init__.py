"""Vector stores for ``oq.knowledge``: one interface (``VectorStore``), five built in, more from plugins.

=================  =====================================  ==========================  =========================
Store              Install                                Keeps data                  Keyword ranking
=================  =====================================  ==========================  =========================
``MemoryStore``    nothing                                no                          yes (BM25)
``SQLiteStore``    nothing                                a local file                yes (BM25, SQLite FTS5)
``FaissStore``     ``pip install "orqestra[faiss]"``      a local folder (optional)   no (Orqestra adds it)
``QdrantStore``    ``pip install "orqestra[qdrant]"``     server, cloud or a folder   yes (Qdrant's own BM25)
``ChromaStore``    ``pip install "orqestra[chroma]"``     server, cloud or a folder   Chroma Cloud only (opt-in)
=================  =====================================  ==========================  =========================

By name, for settings files and plugins::

    create_store("qdrant", url="http://localhost:6333")

A package can add a store without any change to Orqestra by declaring an entry point in its ``pyproject.toml``::

    [project.entry-points."orqestra.vector_stores"]
    weaviate = "orqestra_weaviate:WeaviateStore"

and should pass ``orqestra.knowledge.testing.check_vector_store`` first.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from importlib import import_module, metadata
from typing import TYPE_CHECKING, Any

from orqestra.core.errors import ConfigurationError
from orqestra.knowledge.stores.base import CollectionInfo, IndexKind, Match, Metric, StoreCapabilities, SupportsIndexes, VectorRecord, VectorStore
from orqestra.knowledge.stores.memory import MemoryStore
from orqestra.knowledge.stores.sqlite import SQLiteStore

if TYPE_CHECKING:
    from orqestra.knowledge.stores.chroma import ChromaStore
    from orqestra.knowledge.stores.faiss import FaissStore
    from orqestra.knowledge.stores.qdrant import QdrantStore

__all__ = [
    "ChromaStore",
    "CollectionInfo",
    "FaissStore",
    "IndexKind",
    "Match",
    "MemoryStore",
    "Metric",
    "QdrantStore",
    "SQLiteStore",
    "StoreCapabilities",
    "SupportsIndexes",
    "VectorRecord",
    "VectorStore",
    "create_store",
    "register_store",
    "store_names",
]

ENTRY_POINT_GROUP = "orqestra.vector_stores"
_LAZY = {"ChromaStore": "chroma", "FaissStore": "faiss", "QdrantStore": "qdrant"}  # their libraries load on first use
_BUILT_IN: dict[str, str] = {
    "memory": "orqestra.knowledge.stores.memory:MemoryStore",
    "sqlite": "orqestra.knowledge.stores.sqlite:SQLiteStore",
    "faiss": "orqestra.knowledge.stores.faiss:FaissStore",
    "qdrant": "orqestra.knowledge.stores.qdrant:QdrantStore",
    "chroma": "orqestra.knowledge.stores.chroma:ChromaStore",
}
_registered: dict[str, Callable[..., VectorStore]] = {}
_lock = threading.Lock()


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)

    if module is None:
        raise AttributeError(f"module 'orqestra.knowledge.stores' has no attribute {name!r}")

    return getattr(import_module(f"orqestra.knowledge.stores.{module}"), name)


def register_store(name: str, factory: Callable[..., VectorStore], *, replace: bool = False) -> None:
    """Register a vector store under a name, so ``create_store(name)`` and ``KnowledgeBase(store=name)`` can build it.

    Args:
        name: The name, case-insensitive.
        factory: Called with the options given to ``create_store``; returns a ``VectorStore``.
        replace: Allow replacing a store that already has this name.

    Raises:
        ValueError: The name is taken and ``replace`` is False.

    Example:
        ```python
        from orqestra.knowledge.stores import MemoryStore, register_store

        register_store("scratch", MemoryStore)
        ```
    """
    key = name.strip().lower()

    with _lock:
        if (key in _registered or key in _BUILT_IN) and not replace:
            raise ValueError(f"A vector store named '{key}' already exists. Pass replace=True to swap it.")

        _registered[key] = factory


def _plugins() -> dict[str, metadata.EntryPoint]:
    return {ep.name.lower(): ep for ep in metadata.entry_points(group=ENTRY_POINT_GROUP)}


def store_names() -> list[str]:
    """The names ``create_store`` accepts: built-in, registered and installed plugin stores.

    Returns:
        The names, sorted.
    """
    with _lock:
        names = set(_BUILT_IN) | set(_registered)

    return sorted(names | set(_plugins()))


def create_store(name: str, **options: Any) -> VectorStore:
    """Build a vector store by name, which is useful when the choice comes from configuration.

    Args:
        name: ``"memory"``, ``"sqlite"``, ``"faiss"``, ``"qdrant"``, ``"chroma"``, or a registered or plugin name.
        **options: Passed to the store's constructor.

    Returns:
        The store.

    Raises:
        ConfigurationError: No store has that name. The message lists the ones that exist.
        ProviderNotInstalledError: The store's library is not installed. The message gives the install command.

    Example:
        ```python
        from orqestra.knowledge.stores import create_store

        store = create_store("sqlite", path="kb.db")
        ```
    """
    key = name.strip().lower()

    with _lock:
        factory = _registered.get(key)

    if factory is None and key in _BUILT_IN:
        module, attribute = _BUILT_IN[key].split(":")
        factory = getattr(import_module(module), attribute)

    if factory is None:
        plugin = _plugins().get(key)

        if plugin is not None:
            factory = plugin.load()

    if factory is None:
        raise ConfigurationError(f"There is no vector store named '{name}'. Available: {', '.join(store_names())}.")

    return factory(**options)
