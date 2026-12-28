"""What a knowledge base holds and returns: ``Document`` in, ``Chunk`` stored, ``Hit`` out.

A ``Document`` is one source text (a file, a page of a PDF, a web page, a note). The knowledge base splits it into
``Chunk`` pieces, embeds each one, and stores them. A search returns ``Hit`` objects: a chunk, its score, and a
``citation()`` that points back to where the text came from, down to the character positions.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from orqestra.core.blocks import Citation
from orqestra.knowledge.filters import Scalar

__all__ = [
    "RESERVED",
    "Chunk",
    "Document",
    "Hit",
    "check_metadata",
    "chunk_id",
    "content_hash",
    "document_id",
    "document_key",
    "format_hits",
]

#: Metadata keys Orqestra writes on every chunk. Your own keys may not start with ``_``.
RESERVED = {
    "document": "_document",
    "source": "_source",
    "title": "_title",
    "chunk": "_chunk",
    "start": "_start",
    "end": "_end",
    "hash": "_hash",
}
_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")
_NAMESPACE = uuid.UUID("6f1d3f0e-9a52-4f6c-8f5e-0c7a4b1e2d33")  # fixed: ids must not change between versions


def check_metadata(metadata: Mapping[str, Any] | None, *, where: str = "metadata") -> dict[str, Scalar]:
    """A copy of ``metadata`` after checking it can be stored and filtered by every vector store.

    Keys: letters, digits, ``_`` and ``-``, at most 64 characters, not starting with ``_`` (Orqestra's own keys do).
    Values: ``str``, ``int``, ``float`` or ``bool``; ``None`` values are dropped.

    Raises:
        ValueError: A key some store could not keep.
        TypeError: A value that is not ``str``, ``int``, ``float`` or ``bool`` (lists and nested objects included).
    """
    checked: dict[str, Scalar] = {}

    for key, value in (metadata or {}).items():
        if not isinstance(key, str) or not _KEY.match(key):
            raise ValueError(
                f"{where} key {key!r} is not allowed: use letters, digits, '_' and '-' (at most 64), not starting with '_' or containing '.'."
            )

        if value is None:
            continue

        if not isinstance(value, str | int | float | bool):
            raise TypeError(f"{where}[{key!r}] is a {type(value).__name__}; values must be str, int, float or bool.")

        checked[key] = value

    return checked


def document_key(document: Document) -> str:
    """What identifies a document: its ``id``, else its ``source``, else its text (so equal notes are stored once)."""
    if document.id or document.source:
        return f"key:{document.id or document.source}"

    return f"text:{hashlib.sha256(document.text.encode('utf-8')).hexdigest()}"


def document_id(key: str, *, tenant: str | None = None) -> str:
    """The stored id of a document: a UUID from its key and the tenant, so two tenants adding the same file never
    share or overwrite each other's chunks. ``key`` is a ``document_key`` or the id or source you gave."""
    basis = key if key.startswith(("key:", "text:")) else f"key:{key}"

    return str(uuid.uuid5(_NAMESPACE, f"{tenant or ''}|{basis}"))


def chunk_id(document: str, index: int) -> str:
    """The id of chunk ``index`` of a document: a UUID, which every vector store accepts (Qdrant needs one)."""
    return str(uuid.uuid5(_NAMESPACE, f"{document}#{index}"))


def content_hash(text: str, metadata: Mapping[str, Any], splitter: str) -> str:
    """Changes when the text, the metadata or the way it is split changes: then the document is indexed again."""
    payload = json.dumps(
        {"text": text, "metadata": dict(sorted(metadata.items())), "split": splitter}, sort_keys=True, default=str
    )

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True, slots=True)
class Document:
    """One source text.

    Attributes:
        text: The text.
        source: Where it came from: a path, a web address, or a name you choose. Shown in citations.
        id: What identifies it; leave empty to use ``source`` (or the text when there is no source). Adding a document
            with the same id again replaces the old one if anything changed, and does nothing if it did not.
            Loaders set it for parts of one file (``"report.pdf#page=3"``).
        title: A title for citations.
        metadata: Your labels (``{"lang": "yo", "year": 2024}``), stored on every chunk and usable in filters.
    """

    text: str
    source: str = ""
    id: str = ""
    title: str | None = None
    metadata: Mapping[str, Scalar] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError(f"Document text must be a str, not {type(self.text).__name__}.")

        object.__setattr__(self, "metadata", MappingProxyType(check_metadata(self.metadata, where="Document.metadata")))


@dataclass(frozen=True, slots=True)
class Chunk:
    """A piece of a document, as stored.

    ``start`` and ``end`` are character positions in the document's text, so ``document.text[start:end]`` is this
    chunk's text (before surrounding whitespace was trimmed).
    """

    id: str
    text: str
    document_id: str
    source: str
    index: int
    start: int
    end: int
    title: str | None = None
    metadata: Mapping[str, Scalar] = field(default_factory=dict)

    @property
    def section(self) -> str | None:
        """The heading path the chunk sits under (``"Refunds > Damaged items"``), when split by heading."""
        value = self.metadata.get("section")

        return value if isinstance(value, str) else None

    @property
    def page(self) -> int | None:
        """The page number, when the loader recorded one (PDFs do)."""
        value = self.metadata.get("page")

        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def to_payload(self, *, content_hash: str = "") -> dict[str, Scalar]:
        """The metadata stored in the vector store: your keys plus Orqestra's (``_document``, ``_source`` ...)."""
        payload: dict[str, Scalar] = dict(self.metadata)
        payload.update(
            {
                RESERVED["document"]: self.document_id,
                RESERVED["source"]: self.source,
                RESERVED["chunk"]: self.index,
                RESERVED["start"]: self.start,
                RESERVED["end"]: self.end,
            }
        )

        if self.title:
            payload[RESERVED["title"]] = self.title

        if content_hash:
            payload[RESERVED["hash"]] = content_hash

        return payload

    @classmethod
    def from_payload(cls, id: str, text: str, payload: Mapping[str, Any]) -> Chunk:
        """Rebuild a chunk from what a store returned."""

        def number(key: str) -> int:
            value = payload.get(RESERVED[key])

            return int(value) if isinstance(value, int | float) and not isinstance(value, bool) else 0

        own = {k: v for k, v in payload.items() if not k.startswith("_") and isinstance(v, str | int | float | bool)}
        title = payload.get(RESERVED["title"])

        return cls(
            id=id,
            text=text,
            document_id=str(payload.get(RESERVED["document"], "")),
            source=str(payload.get(RESERVED["source"], "")),
            index=number("chunk"),
            start=number("start"),
            end=number("end"),
            title=str(title) if title else None,
            metadata=MappingProxyType(own),
        )


@dataclass(frozen=True, slots=True)
class Hit:
    """One search result.

    Attributes:
        chunk: The text found and where it came from.
        score: Higher is better. Its scale depends on the mode: cosine similarity for dense search, BM25 for keyword
            search, the fused rank score for hybrid search. Compare scores within one search, not across modes.
        rank: 1 for the best hit.
        scores: Every score behind the result (``{"dense": 0.82, "keyword": 4.1, "fused": 0.032}``).
        vector: The chunk's vector, when it was asked for.
    """

    chunk: Chunk
    score: float
    rank: int
    scores: Mapping[str, float] = field(default_factory=dict)
    vector: tuple[float, ...] | None = None

    @property
    def text(self) -> str:
        return self.chunk.text

    @property
    def source(self) -> str:
        return self.chunk.source

    @property
    def id(self) -> str:
        return self.chunk.id

    @property
    def metadata(self) -> Mapping[str, Scalar]:
        return self.chunk.metadata

    def citation(self) -> Citation:
        """A citation for this hit: title, address (when the source is a web address), the text, its position."""
        source = self.chunk.source
        is_url = source.startswith(("http://", "https://"))

        return Citation(
            title=self.chunk.title or (None if is_url else source) or None,
            url=source if is_url else None,
            cited_text=self.chunk.text,
            start_index=self.chunk.start,
            end_index=self.chunk.end,
            provider_data={
                "chunk_id": self.chunk.id,
                "document_id": self.chunk.document_id,
                **({"page": self.chunk.page} if self.chunk.page else {}),
                **({"section": self.chunk.section} if self.chunk.section else {}),
            },
        )

    def __repr__(self) -> str:
        preview = self.chunk.text[:60].replace("\n", " ")

        return f"Hit(rank={self.rank}, score={self.score:.4f}, source={self.chunk.source!r}, text={preview!r})"


def format_hits(hits: Iterable[Hit], *, max_chars: int | None = None, separator: str = "\n\n") -> str:
    """Search hits as numbered passages for a prompt, so the model can cite them as [1], [2]::

        [1] Mixed Precision Training, page 3
        <the passage>

    The label is the document's title (else its source), then its section and page when known. ``max_chars`` cuts
    each passage. Use it in a chain: ``retriever >> fn(format_hits)``.
    """
    blocks = []

    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        label = chunk.title or chunk.source.rsplit("/", 1)[-1] or chunk.source
        details = [label, *([chunk.section] if chunk.section else []), *([f"page {chunk.page}"] if chunk.page else [])]
        text = chunk.text if max_chars is None or len(chunk.text) <= max_chars else chunk.text[:max_chars].rstrip() + " ..."
        blocks.append(f"[{number}] {', '.join(details)}\n{text.strip()}")

    return separator.join(blocks)
