"""PDFs into ``Document`` objects: one per page (or one for the whole file), with clean text and rich metadata.

    from orqestra.knowledge import iter_pdf, load_pdf

    load_pdf("paper.pdf")                                   # one document per page
    load_pdf("locked.pdf", password="...")                  # an encrypted PDF
    load_pdf("scan.pdf", ocr="rapidocr")                    # a scanned PDF, or text inside images (orqestra[ocr])
    load_pdf("book.pdf", pages=range(10))                   # the first 10 pages
    load_pdf("https://arxiv.org/pdf/1710.03740v3")          # a web address
    for page in iter_pdf("huge.pdf"): ...                   # one page at a time

``load("paper.pdf")`` and ``kb.add("paper.pdf")`` use ``load_pdf`` with its defaults.

**Metadata** on every page: ``page`` (from 0, as Python counts), ``page_label`` (the number printed on the page,
such as ``"iv"``), ``total_pages``, ``source`` (the path, the web address, or the name given for bytes),
``loaded_from`` (``"file"``, ``"web"`` or ``"bytes"``), and, when the PDF has bookmarks, ``section`` (the section in progress at the top of
the page) and ``section_starts`` (the sections that begin on it, joined by ``" | "``); then what the PDF says about itself when it says it: ``title``, ``author``, ``subject``, ``keywords``,
``creator``, ``producer``, ``creationdate`` and ``moddate`` (ISO 8601). Pages with text read by OCR have ``ocr: True``.

**Clean text** (``clean=True``, the default):

* typographic ligatures become letters ("\ufb02oat" becomes "float"), and invisible characters (soft hyphens,
  zero-width spaces, NULs) are removed, so keyword search finds the words;
* a word hyphenated across a line break is joined ("in-\\ncreases" becomes "increases"), but the hyphen is kept when
  the hyphenated word appears elsewhere in the same PDF ("half-precision"), or before a capital or a digit;
* lines repeated at the top or bottom of most pages (running headers and footers, page numbers) are removed, so they
  do not fill every chunk (``strip_repeated=False`` keeps them).
"""

from __future__ import annotations

import io
import os
import re
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Literal

from orqestra.core.errors import DocumentLoadError, ProviderNotInstalledError
from orqestra.knowledge.types import Document

__all__ = ["OcrFunction", "PdfExtraction", "PdfMode", "iter_pdf", "load_pdf", "rapidocr"]

PdfMode = Literal["page", "single"]
PdfExtraction = Literal["plain", "layout"]

#: Reads the text in one image. It gets the image as PNG bytes and returns its text (``""`` for none).
OcrFunction = Callable[[bytes], str]

_LIGATURES = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
        "\u00ad": None,  # soft hyphen
        "\u200b": None,  # zero-width space
        "\ufeff": None,  # zero-width no-break space (byte-order mark)
        "\x00": None,
    }
)
_SPLIT_WORD = re.compile(r"([^\W\d_]+)-\n([a-z][^\W\d_]*)")
_HYPHENATED = re.compile(r"[^\W\d_]+-[^\W\d_]+")
_DIGITS = re.compile(r"\d+")
_ROMAN = re.compile(r"^[ivxlcdm]+$")
_EDGE = 3  # lines at the top and at the bottom of a page where headers and footers are looked for
_LAZY_WINDOW = 8  # pages iter_pdf reads before the first one is returned, to learn the headers and hyphenated words
_MIN_IMAGE = 32  # pixels: smaller images (bullets, rules, logos) are not read by OCR

_PDF_INFO = {  # the PDF's document information, under the names LangChain's PyPDFLoader uses
    "/Title": "title",
    "/Author": "author",
    "/Subject": "subject",
    "/Keywords": "keywords",
    "/Creator": "creator",
    "/Producer": "producer",
}


# ---------------------------------------------------------------------- text clean-up
def _clean_pdf_text(text: str, compounds: frozenset[str] = frozenset()) -> str:
    """Ligatures and invisible characters fixed, and words broken across lines joined (see the module docstring).
    ``compounds`` are hyphenated words (lower case) the document writes on one line, whose hyphen is kept."""

    def join(match: re.Match[str]) -> str:
        first, rest = match.group(1), match.group(2)
        return f"{first}-{rest}" if f"{first}-{rest}".lower() in compounds else first + rest

    return _SPLIT_WORD.sub(join, text.translate(_LIGATURES)).strip()


def _pdf_compounds(texts: Iterable[str]) -> frozenset[str]:
    """Hyphenated words written on one line somewhere in the document, in lower case."""
    return frozenset(word.lower() for text in texts for word in _HYPHENATED.findall(text))


def _line_key(line: str) -> str:
    """A line with its numbers made alike, so "Page 3 of 12" and "Page 4 of 12" (or "3" and "4") count as one."""
    key = " ".join(_DIGITS.sub("#", line).split()).lower()
    return "#" if _ROMAN.match(key) else key


def _edges(lines: Sequence[str]) -> tuple[list[int], list[int]]:
    """Indexes of the first and of the last few non-empty lines of a page: at most ``_EDGE`` each, and at most a third
    of the page's lines, so a short page keeps its body."""
    filled = [i for i, line in enumerate(lines) if line.strip()]
    size = min(_EDGE, len(filled) // 3)
    return filled[:size], (filled[-size:] if size else [])


def _keys(text: str) -> tuple[set[str], set[str]]:
    top, bottom = _edges(text.split("\n"))
    lines = text.split("\n")
    return {_line_key(lines[i]) for i in top} - {""}, {_line_key(lines[i]) for i in bottom} - {""}


def _repeated_lines(texts: Sequence[str]) -> frozenset[str]:
    """Lines that sit at the top of at least half of the pages, or at the bottom of at least half (and of three pages
    or more): running headers, footers and page numbers. Returned as ``"top:<key>"`` and ``"bottom:<key>"``."""
    if len(texts) < 3:
        return frozenset()

    counts: Counter[str] = Counter()
    for text in texts:
        top, bottom = _keys(text)
        counts.update(f"top:{key}" for key in top)
        counts.update(f"bottom:{key}" for key in bottom)

    needed = max(3, (len(texts) + 1) // 2)
    return frozenset(key for key, count in counts.items() if count >= needed)


def _strip_repeated(text: str, repeated: frozenset[str]) -> str:
    """``text`` without its repeated header and footer lines; unchanged if that would leave nothing."""
    if not repeated:
        return text
    lines = text.split("\n")
    top, bottom = _edges(lines)
    drop = {i for i in top if f"top:{_line_key(lines[i])}" in repeated} | {
        i for i in bottom if f"bottom:{_line_key(lines[i])}" in repeated
    }
    kept = "\n".join(line for i, line in enumerate(lines) if i not in drop)
    return kept if kept.strip() else text


# ---------------------------------------------------------------------- metadata
def _pdf_info(reader: Any) -> dict[str, Any]:
    """Title, author, subject, keywords, creator, producer, and creation and modification dates (ISO 8601) of a PDF.
    Empty and unreadable fields are left out."""
    info = reader.metadata
    found: dict[str, Any] = {}

    if info is None:
        return found

    for key, name in _PDF_INFO.items():
        value = info.get(key)
        text = str(value).strip() if value is not None else ""

        if text:
            found[name] = text

    for attribute, name in (("creation_date", "creationdate"), ("modification_date", "moddate")):
        try:
            moment = getattr(info, attribute)
        except Exception:  # noqa: BLE001, S112 - a malformed date in a PDF is common; it is left out
            continue

        if moment is not None:
            found[name] = moment.isoformat()

    return found


def _pdf_label(reader: Any, index: int) -> str:
    try:
        return str(reader.page_labels[index])
    except Exception:  # noqa: BLE001 - broken page-label trees exist; fall back to the page number
        return str(index + 1)


def _sections(reader: Any) -> list[tuple[str | None, tuple[str, ...]]]:
    """For every page: the section in progress at its top (the last bookmark that starts on an earlier page, ``None``
    before the first one), and the bookmarks that start on the page, in order."""
    starts: list[tuple[int, int, str]] = []  # (page index, order, title)

    def walk(items: Any) -> None:
        for item in items:
            if isinstance(item, list):
                walk(item)
                continue
            try:
                index = reader.get_destination_page_number(item)
            except Exception:  # noqa: BLE001, S112 - a bookmark to nowhere is skipped
                continue
            title = " ".join(str(getattr(item, "title", "") or "").split())
            if index is not None and index >= 0 and title:
                starts.append((index, len(starts), title))

    try:
        walk(reader.outline)
    except Exception:  # noqa: BLE001 - a broken outline gives no sections, not a failed load
        starts = []

    starts.sort()
    sections: list[tuple[str | None, tuple[str, ...]]] = []
    current: str | None = None
    position = 0

    for page in range(len(reader.pages)):
        here: list[str] = []
        while position < len(starts) and starts[position][0] == page:
            here.append(starts[position][2])
            position += 1
        sections.append((current, tuple(here)))
        if here:
            current = here[-1]

    return sections


# ---------------------------------------------------------------------- OCR
_rapid_lock = threading.Lock()
_rapid_engine: Any = None


def rapidocr() -> OcrFunction:
    """Orqestra's OCR reader, built on RapidOCR (the engine LangChain's PDF loader uses). Its models ship inside the
    package, so it works offline: ``pip install "orqestra[ocr]"``. ``load_pdf(..., ocr="rapidocr")`` uses it.

    Raises:
        ProviderNotInstalledError: ``rapidocr-onnxruntime`` is not installed.
    """
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ProviderNotInstalledError(
            'Reading text in images (OCR) needs RapidOCR. Install it with: pip install "orqestra[ocr]"',
            package="rapidocr-onnxruntime",
            install_command='pip install "orqestra[ocr]"',
        ) from exc

    def read(image: bytes) -> str:
        global _rapid_engine

        with _rapid_lock:  # one engine, loaded once (loading the models takes a moment)
            if _rapid_engine is None:
                _rapid_engine = RapidOCR()
            result, _ = _rapid_engine(image)

        return "\n".join(str(line[1]) for line in result or [] if len(line) > 1 and str(line[1]).strip())

    return read


def _ocr_function(ocr: str | OcrFunction | None) -> OcrFunction | None:
    if ocr is None or callable(ocr):
        return ocr
    if ocr == "rapidocr":
        return rapidocr()
    raise ValueError(f"ocr must be 'rapidocr', a function from image bytes to text, or None; not {ocr!r}.")


def _page_images(page: Any) -> tuple[list[bytes], int]:
    """The page's images as PNG bytes (tiny ones skipped), and how many could not be decoded."""
    found: list[bytes] = []
    unread = 0

    try:
        images = list(page.images)
    except Exception:  # noqa: BLE001 - an image pypdf cannot list (an unsupported filter) is counted below
        return found, 1

    for item in images:
        try:
            picture = item.image
            if picture is None or min(picture.size) < _MIN_IMAGE:
                continue
            out = io.BytesIO()
            picture.convert("RGB").save(out, format="PNG")
            found.append(out.getvalue())
        except Exception:  # noqa: BLE001 - one undecodable image (JBIG2, CCITT without a codec) does not stop the page
            unread += 1

    return found, unread


# ---------------------------------------------------------------------- reading
@dataclass
class _Page:
    number: int
    text: str
    ocr: bool
    unread_images: int


def _open(raw: bytes, source: str, password: str | None) -> Any:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as exc:
        raise DocumentLoadError(
            f'{source} is a PDF; reading PDFs needs pypdf. Install it with: pip install "orqestra[pdf]"', source=source
        ) from exc

    try:
        reader = PdfReader(io.BytesIO(raw))
    except PdfReadError as exc:
        raise DocumentLoadError(f"{source} is not a readable PDF: {exc}", source=source, raw_error=exc) from exc

    if reader.is_encrypted:
        try:
            opened = reader.decrypt(password or "")
        except Exception as exc:  # e.g. an encryption method that needs the cryptography package
            raise DocumentLoadError(
                f"{source} is an encrypted PDF that could not be opened: {exc}", source=source, raw_error=exc
            ) from exc

        if not opened:  # pypdf returns NOT_DECRYPTED (0) for a wrong password rather than raising
            hint = "the password is wrong" if password else "pass its password: load_pdf(path, password=...)"
            raise DocumentLoadError(f"{source} is a password-protected PDF; {hint}.", source=source)

    return reader


def _chosen(pages: Iterable[int] | None, total: int, source: str) -> list[int]:
    if pages is None:
        return list(range(1, total + 1))
    chosen = sorted(set(pages))
    wrong = [p for p in chosen if not 0 <= p < total]
    if wrong:
        raise ValueError(f"{source} has pages 0 to {total - 1}; pages {wrong} do not exist (pages count from 0).")
    return [p + 1 for p in chosen]  # the reader counts from 1 inside


class _Reader:
    """Reads chosen pages one at a time; the clean-up learns repeated lines and hyphenated words from ``window`` pages
    first (all of them for ``load_pdf``), then keeps learning hyphenated words as it goes."""

    def __init__(
        self,
        raw: bytes,
        source: str,
        name: str,
        *,
        password: str | None,
        pages: Iterable[int] | None,
        extraction: str,
        clean: bool,
        strip_repeated: bool,
        sections: bool,
        ocr: OcrFunction | None,
        origin: str,
    ) -> None:
        if extraction not in ("plain", "layout"):
            raise ValueError(f"extraction must be 'plain' or 'layout', not {extraction!r}.")

        self.reader = _open(raw, source, password)
        self.source, self.extraction, self.clean, self.strip, self.ocr = source, extraction, clean, strip_repeated, ocr
        self.numbers = _chosen(pages, len(self.reader.pages), source)
        info = _pdf_info(self.reader)
        self.title = info.get("title") or name
        self.common: dict[str, Any] = {**info, "total_pages": len(self.reader.pages), "source": source, "loaded_from": origin}
        self.sections = _sections(self.reader) if sections else [(None, ())] * len(self.reader.pages)

    def _raw(self, number: int) -> _Page:
        page = self.reader.pages[number - 1]
        text = page.extract_text(extraction_mode=self.extraction) or ""
        used_ocr, unread = False, 0

        if self.ocr is not None:
            images, unread = _page_images(page)
            found = [t.strip() for t in (self.ocr(image) for image in images) if t and t.strip()]
            if found:
                text, used_ocr = "\n\n".join(filter(None, [text.strip(), *found])), True

        return _Page(number, text.translate(_LIGATURES) if self.clean else text, used_ocr, unread)

    def pages(self, window: int | None) -> Iterator[_Page]:
        numbers = iter(self.numbers)
        first = [self._raw(n) for n in islice(numbers, window if window is not None else len(self.numbers))]
        repeated = _repeated_lines([p.text for p in first]) if self.clean and self.strip else frozenset()
        compounds = set(_pdf_compounds(p.text for p in first)) if self.clean else set()

        def finish(page: _Page) -> _Page:
            if not self.clean:
                return _Page(page.number, page.text.strip(), page.ocr, page.unread_images)
            compounds.update(_pdf_compounds([page.text]))
            text = _clean_pdf_text(_strip_repeated(page.text, repeated), frozenset(compounds))
            return _Page(page.number, text, page.ocr, page.unread_images)

        for page in first:
            yield finish(page)
        for number in numbers:
            yield finish(self._raw(number))

    def document(self, page: _Page) -> Document:
        metadata: dict[str, Any] = {**self.common, "page": page.number - 1, "page_label": _pdf_label(self.reader, page.number - 1)}
        running, starting = self.sections[page.number - 1]
        if running:
            metadata["section"] = running
        if starting:
            metadata["section_starts"] = " | ".join(starting)
        if page.ocr:
            metadata["ocr"] = True
        if page.unread_images:
            metadata["unread_images"] = page.unread_images
        return Document(
            page.text, source=self.source, id=f"{self.source}#page={page.number}", title=self.title, metadata=metadata
        )

    def no_text(self) -> DocumentLoadError:
        hint = (
            "the OCR found no text either"
            if self.ocr is not None
            else 'it needs OCR: load_pdf(path, ocr="rapidocr") after pip install "orqestra[ocr]"'
        )
        return DocumentLoadError(f"{self.source} has no text layer (a scanned PDF); {hint}.", source=self.source)


# ---------------------------------------------------------------------- public
def _input(pdf: str | os.PathLike[str] | bytes, source: str | None, max_bytes: int) -> tuple[bytes, str, str, str]:
    """``(bytes, source, name, origin)`` for a path, a web address or bytes; origin is ``"file"``, ``"web"`` or ``"bytes"``."""
    if isinstance(pdf, bytes):
        where = source or "document.pdf"
        return pdf, where, where.rsplit("/", 1)[-1].removesuffix(".pdf"), "bytes"

    text = os.fspath(pdf)
    if isinstance(text, str) and text.startswith(("http://", "https://")):
        from orqestra.knowledge.load import _fetch_bytes

        raw, url = _fetch_bytes(text, max_bytes=max_bytes)
        return raw, source or url, url.rstrip("/").rsplit("/", 1)[-1] or url, "web"

    path = Path(text)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DocumentLoadError(f"Could not read {path}: {exc.strerror or exc}", source=str(path), raw_error=exc) from exc
    return raw, source or path.as_posix(), path.stem, "file"


def _merged(document: Document, metadata: Mapping[str, Any] | None) -> Document:
    if not metadata:
        return document
    return Document(
        document.text, source=document.source, id=document.id, title=document.title, metadata={**metadata, **document.metadata}
    )


def iter_pdf(
    pdf: str | os.PathLike[str] | bytes,
    *,
    password: str | None = None,
    pages: Iterable[int] | None = None,
    extraction: PdfExtraction = "plain",
    clean: bool = True,
    strip_repeated: bool = True,
    sections: bool = True,
    ocr: Literal["rapidocr"] | OcrFunction | None = None,
    source: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    max_bytes: int = 50_000_000,
) -> Iterator[Document]:
    """The pages of a PDF one at a time, as they are read: for very long PDFs, or to show progress.

    The same options as ``load_pdf`` (except ``mode``). The clean-up learns running headers and hyphenated words from
    the first 8 pages before returning the first one, then keeps learning hyphenated words, so a page may differ
    slightly from ``load_pdf``, which learns from all pages first. Pages without text are left out.
    """
    raw, where, name, origin = _input(pdf, source, max_bytes)
    reader = _Reader(
        raw,
        where,
        name,
        password=password,
        pages=pages,
        extraction=extraction,
        clean=clean,
        strip_repeated=strip_repeated,
        sections=sections,
        ocr=_ocr_function(ocr),
        origin=origin,
    )
    found = False

    for page in reader.pages(_LAZY_WINDOW):
        if page.text:
            found = True
            yield _merged(reader.document(page), metadata)

    if not found and reader.numbers:
        raise reader.no_text()


def load_pdf(
    pdf: str | os.PathLike[str] | bytes,
    *,
    password: str | None = None,
    mode: PdfMode = "page",
    pages_delimiter: str = "\n\f",
    pages: Iterable[int] | None = None,
    extraction: PdfExtraction = "plain",
    clean: bool = True,
    strip_repeated: bool = True,
    sections: bool = True,
    ocr: Literal["rapidocr"] | OcrFunction | None = None,
    source: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    max_bytes: int = 50_000_000,
) -> list[Document]:
    """Documents from a PDF: a file, a web address or bytes. ``load("x.pdf")`` is ``load_pdf("x.pdf")``.

    Args:
        pdf: A path, an ``http(s)`` address (fetched with the toolkit's safe client: public addresses only), or the
            PDF's bytes (then give ``source``, the name shown in citations).
        password: For an encrypted PDF.
        mode: ``"page"``, one document per page (pages without text are left out); or ``"single"``, the whole PDF as
            one document, pages joined by ``pages_delimiter`` (no ``page`` or ``section`` in its metadata).
        pages: Only these pages, counted from 0 (``range(10)`` for the first ten).
        extraction: ``"plain"``, text in reading order; or ``"layout"``, which keeps the page's columns and spacing
            (pypdf's layout mode; better for tables, worse for flowing text).
        clean: Fix ligatures, invisible characters and words split across lines (see the module docstring).
            ``False`` gives pypdf's text unchanged (``strip_repeated`` then does nothing either).
        strip_repeated: Remove lines repeated at the top or bottom of most pages (headers, footers, page numbers).
        sections: Add ``section`` (in progress at the top of the page) and ``section_starts`` (beginning on the page)
            from the PDF's bookmarks.
        ocr: Also read text inside the pages' images: ``"rapidocr"`` (``pip install "orqestra[ocr]"``, works
            offline) or your own function from PNG bytes to text. This is what reads a scanned PDF. Slow: about a
            second per image on a laptop.
        metadata: Added to every document.
        max_bytes: Most bytes downloaded for a web address.

    Raises:
        DocumentLoadError: Not a PDF, a wrong or missing password, no text (a scanned PDF without ``ocr``), a web
            address that cannot be fetched, or pypdf is not installed (``pip install "orqestra[pdf]"``).
        ValueError: An unknown ``mode``, ``extraction`` or ``ocr``, or a page that does not exist.
    """
    if mode not in ("page", "single"):
        raise ValueError(f"mode must be 'page' or 'single', not {mode!r}.")

    raw, where, name, origin = _input(pdf, source, max_bytes)
    reader = _Reader(
        raw,
        where,
        name,
        password=password,
        pages=pages,
        extraction=extraction,
        clean=clean,
        strip_repeated=strip_repeated,
        sections=sections,
        ocr=_ocr_function(ocr),
        origin=origin,
    )
    read = list(reader.pages(None))

    if not any(page.text for page in read) and reader.numbers:
        raise reader.no_text()

    if mode == "single":
        extra: dict[str, Any] = {"ocr": True} if any(p.ocr for p in read) else {}
        whole = Document(
            pages_delimiter.join(p.text for p in read).strip(),
            source=where,
            id=where,
            title=reader.title,
            metadata={**reader.common, **extra},
        )
        return [_merged(whole, metadata)]

    return [_merged(reader.document(page), metadata) for page in read if page.text]


def _pdf(raw: bytes, source: str, name: str, origin: str = "file") -> list[Document]:
    """The reader ``load`` uses for ``.pdf`` files and PDF web pages: ``load_pdf`` with its defaults."""
    reader = _Reader(
        raw,
        source,
        name,
        password=None,
        pages=None,
        extraction="plain",
        clean=True,
        strip_repeated=True,
        sections=True,
        ocr=None,
        origin=origin,
    )
    read = list(reader.pages(None))
    if not any(page.text for page in read) and reader.numbers:
        raise reader.no_text()
    return [reader.document(page) for page in read if page.text]
