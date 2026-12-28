"""Loaders: files, folders and web pages into ``Document`` objects.

    from orqestra.knowledge import load, load_url

    load("handbook.pdf")              # one Document per page: page, page_label, total_pages, author, dates ...
    load_pdf("locked.pdf", password="...", mode="single")   # every PDF option
    load("docs/")                     # every readable file in the folder and below
    load("prices.csv")                # one Document per row, with metadata {"row": n}
    await load_url("https://example.com/faq")

========================================  ==================================================  =================
Kind                                      Becomes                                             Needs
========================================  ==================================================  =================
.txt .text .log .md .markdown .mdx .rst   one document                                        nothing
.html .htm                                one document, cleaned to Markdown                   nothing
.csv .tsv                                 one document per row ("column: value" lines)        nothing
.json                                     one per item of a top-level list, else one          nothing
.jsonl .ndjson                            one per line                                        nothing
.pdf                                      one per page (``load_pdf`` for every option)        ``orqestra[pdf]``
web address                               one (a PDF: one per page)                           nothing
========================================  ==================================================  =================

A file that cannot be read raises ``DocumentLoadError``. In a folder, such files are skipped and listed in
``skipped`` (the knowledge base reports them in its result and trace), so one bad file never stops an import and none
is lost silently. Hidden files and folders, ``__pycache__`` and ``node_modules`` are not read.

Web pages are fetched with the toolkit's safe client: public http(s) addresses only (every redirect checked again),
at most ``max_bytes`` downloaded. Text read from files and pages is data: it is never treated as instructions.
"""

from __future__ import annotations

import csv
import io
import json
import os
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from orqestra.core.errors import DocumentLoadError
from orqestra.knowledge.pdf import _pdf, iter_pdf, load_pdf
from orqestra.knowledge.types import Document
from orqestra.llm.streaming import run_sync

__all__ = ["SUPPORTED_SUFFIXES", "aload_url", "iter_pdf", "load", "load_pdf", "load_url", "read_path"]

_SKIP_DIRS = {"__pycache__", "node_modules"}
_TEXT = {".txt", ".text", ".log", ".md", ".markdown", ".mdx", ".rst"}


def _decode(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig",):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue

    return raw.decode("cp1252", errors="replace")  # old Windows files; never fails


def _first_heading(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()

        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or None

        if stripped:
            return None

    return None


def _text(raw: bytes, source: str, name: str) -> list[Document]:
    text = _decode(raw)

    return [Document(text, source=source, title=_first_heading(text) or name)] if text.strip() else []


def _html(raw: bytes, source: str, name: str) -> list[Document]:
    from orqestra.toolkit._html import html_to_markdown

    page = html_to_markdown(_decode(raw), base_url=source if source.startswith(("http://", "https://")) else "")

    return [Document(page.markdown, source=source, title=page.title or name)] if page.markdown.strip() else []


def _scalar(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _lines(item: Mapping[str, Any]) -> str:
    return "\n".join(f"{key}: {_scalar(value)}" for key, value in item.items() if value not in (None, ""))


def _csv(raw: bytes, source: str, name: str, delimiter: str) -> list[Document]:
    rows = csv.DictReader(io.StringIO(_decode(raw)), delimiter=delimiter)
    documents = []

    for number, row in enumerate(rows, start=1):
        text = _lines({k or f"column {i}": v for i, (k, v) in enumerate(row.items(), start=1)})

        if text:
            documents.append(Document(text, source=source, id=f"{source}#row={number}", title=name, metadata={"row": number}))

    return documents


def _json(raw: bytes, source: str, name: str) -> list[Document]:
    data = json.loads(_decode(raw))

    if isinstance(data, list):
        return [
            Document(
                _lines(item) if isinstance(item, Mapping) else _scalar(item),
                source=source,
                id=f"{source}#item={n}",
                title=name,
                metadata={"item": n},
            )
            for n, item in enumerate(data, start=1)
            if item not in (None, "", {}, [])
        ]

    text = _lines(data) if isinstance(data, Mapping) else _scalar(data)

    return [Document(text, source=source, title=name)] if text.strip() else []


def _jsonl(raw: bytes, source: str, name: str) -> list[Document]:
    documents = []

    for number, line in enumerate(_decode(raw).splitlines(), start=1):
        if not line.strip():
            continue

        item = json.loads(line)
        text = _lines(item) if isinstance(item, Mapping) else _scalar(item)
        documents.append(Document(text, source=source, id=f"{source}#line={number}", title=name, metadata={"line": number}))

    return documents


_READERS: dict[str, Callable[[bytes, str, str], list[Document]]] = {
    **{suffix: _text for suffix in _TEXT},
    ".html": _html,
    ".htm": _html,
    ".csv": lambda raw, source, name: _csv(raw, source, name, ","),
    ".tsv": lambda raw, source, name: _csv(raw, source, name, "\t"),
    ".json": _json,
    ".jsonl": _jsonl,
    ".ndjson": _jsonl,
    ".pdf": _pdf,
}
#: File endings ``load`` reads.
SUPPORTED_SUFFIXES = frozenset(_READERS)


def _with_metadata(documents: list[Document], metadata: Mapping[str, Any] | None) -> list[Document]:
    if not metadata:
        return documents

    return [Document(d.text, source=d.source, id=d.id, title=d.title, metadata={**metadata, **d.metadata}) for d in documents]


def _read_file(path: Path) -> list[Document]:
    reader = _READERS.get(path.suffix.lower())

    if reader is None:
        raise DocumentLoadError(
            f"{path} is a {path.suffix or 'file without an ending'}; readable kinds: {', '.join(sorted(SUPPORTED_SUFFIXES))}.",
            source=str(path),
        )

    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DocumentLoadError(f"Could not read {path}: {exc.strerror or exc}", source=str(path), raw_error=exc) from exc

    try:
        return reader(raw, path.as_posix(), path.stem)
    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(f"Could not read {path}: {type(exc).__name__}: {exc}", source=str(path), raw_error=exc) from exc


def _walk(folder: Path) -> Iterable[Path]:
    for root, directories, files in os.walk(folder):
        directories[:] = sorted(d for d in directories if not d.startswith(".") and d not in _SKIP_DIRS)

        for name in sorted(files):
            if not name.startswith("."):
                yield Path(root) / name


def read_path(path: str | os.PathLike[str], *, metadata: Mapping[str, Any] | None = None) -> tuple[list[Document], list[str]]:
    """Read a file or a folder, and report what could not be read.

    Use this instead of ``load`` when you want to know which files in a folder were left out.

    Args:
        path: A file or folder. A folder is read recursively; hidden files, ``__pycache__`` and ``node_modules``
            are not read.
        metadata: Labels added to every document. A document's own metadata wins.

    Returns:
        ``(documents, skipped)``, where ``skipped`` holds ``"path: reason"`` strings for files in a folder that
        could not be read.

    Raises:
        DocumentLoadError: A single file could not be read, or ``path`` does not exist.

    Example:
        ```python
        from orqestra.knowledge.load import read_path

        documents, skipped = read_path("docs/")
        ```
    """
    target = Path(path)

    if target.is_file():
        return _with_metadata(_read_file(target), metadata), []

    if not target.is_dir():
        raise DocumentLoadError(
            f"{path} is not a file or folder. To add text directly, use add_text(...); for a web page, pass its full https:// address.",
            source=str(path),
        )

    documents: list[Document] = []
    skipped: list[str] = []

    for file in _walk(target):
        if file.suffix.lower() not in _READERS:
            skipped.append(f"{file.as_posix()}: not a readable kind ({file.suffix or 'no ending'})")
            continue

        try:
            documents.extend(_read_file(file))
        except DocumentLoadError as exc:
            skipped.append(f"{file.as_posix()}: {exc.message}")

    return _with_metadata(documents, metadata), skipped


def load(path: str | os.PathLike[str], *, metadata: Mapping[str, Any] | None = None) -> list[Document]:
    """Read documents from a file, or from every readable file in a folder and below.

    The module documentation lists the supported kinds. Unreadable files in a folder are skipped silently here;
    use ``read_path`` to see which. ``KnowledgeBase.add`` calls this for you when you pass it a path.

    Args:
        path: A file or folder.
        metadata: Labels added to every document.

    Returns:
        The documents: one per file, per PDF page, per CSV row or per JSON item.

    Raises:
        DocumentLoadError: A single file could not be read, or ``path`` does not exist.

    Example:
        ```python
        from orqestra.knowledge import load

        documents = load("handbook.pdf", metadata={"department": "hr"})
        ```
    """
    return read_path(path, metadata=metadata)[0]


async def aload_url(
    url: str, *, max_bytes: int = 20_000_000, allow_private: bool = False, metadata: Mapping[str, Any] | None = None
) -> list[Document]:
    """Download a web page and turn it into documents: HTML cleaned to Markdown, a PDF one per page, text as it is.

    Args:
        url: A public ``http`` or ``https`` address.
        max_bytes: The most bytes downloaded.
        allow_private: Also allow addresses on your own network, such as an intranet wiki. It is off by default so
            that an address given by a user or a model cannot reach internal services.
        metadata: Labels added to every document.

    Returns:
        The documents.

    Raises:
        DocumentLoadError: The page could not be fetched, is larger than ``max_bytes``, or is not text.

    Example:
        ```python
        from orqestra.knowledge import load_url

        documents = load_url("https://example.com/faq")      # in async code: await aload_url(...)
        ```
    """
    from orqestra.toolkit._net import FetchError, fetch, new_client

    try:
        async with new_client() as client:
            page = await fetch(client, url, max_bytes=max_bytes, allow_private=allow_private)
    except FetchError as exc:
        raise DocumentLoadError(str(exc), source=url, raw_error=exc) from exc

    kind = page.content_type.split(";")[0].strip().lower()
    name = page.url.rstrip("/").rsplit("/", 1)[-1] or page.url

    if kind == "application/pdf" or page.url.lower().endswith(".pdf"):
        documents = _pdf(page.body, page.url, name, origin="web")
    elif kind in ("text/html", "application/xhtml+xml") or not kind:
        documents = _html(page.body, page.url, name)
    elif kind.startswith("text/") or kind in ("application/json", "application/xml"):
        documents = _text(page.body, page.url, name)
    else:
        raise DocumentLoadError(f"{page.url} is {kind}, which Orqestra cannot read as text.", source=page.url)

    if page.truncated:
        raise DocumentLoadError(
            f"{page.url} is larger than max_bytes={max_bytes}; raise the limit to read all of it.", source=page.url
        )

    return _with_metadata(documents, metadata)


async def _afetch_bytes(url: str, *, max_bytes: int) -> tuple[bytes, str]:
    from orqestra.toolkit._net import FetchError, fetch, new_client

    try:
        async with new_client() as client:
            page = await fetch(client, url, max_bytes=max_bytes, allow_private=False)
    except FetchError as exc:
        raise DocumentLoadError(str(exc), source=url, raw_error=exc) from exc

    if page.truncated:
        raise DocumentLoadError(f"{page.url} is larger than max_bytes={max_bytes}; raise the limit to read all of it.", source=page.url)

    return page.body, page.url


def _fetch_bytes(url: str, *, max_bytes: int) -> tuple[bytes, str]:
    """The body of a public web address (and its final address after redirects), with the toolkit's safe client."""
    return run_sync(_afetch_bytes(url, max_bytes=max_bytes))


def load_url(
    url: str, *, max_bytes: int = 20_000_000, allow_private: bool = False, metadata: Mapping[str, Any] | None = None
) -> list[Document]:
    """Synchronous ``aload_url``. Inside async code, use ``await aload_url(...)``.

    Args:
        url: A public ``http`` or ``https`` address.
        max_bytes: The most bytes downloaded.
        allow_private: Also allow addresses on your own network.
        metadata: Labels added to every document.

    Returns:
        The documents.

    Raises:
        DocumentLoadError: The page could not be fetched or read.
    """
    return run_sync(aload_url(url, max_bytes=max_bytes, allow_private=allow_private, metadata=metadata))
