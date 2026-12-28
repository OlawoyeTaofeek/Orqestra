"""The PDF reader: headers and footers, sections from bookmarks, page subsets, lazy reading, OCR and web addresses."""

from __future__ import annotations

import io
import types
from collections.abc import Sequence

import httpx2
import pytest

from orqestra.errors import DocumentLoadError, ProviderNotInstalledError
from orqestra.knowledge import iter_pdf, load, load_pdf
from orqestra.knowledge.pdf import _clean_pdf_text, _repeated_lines, _strip_repeated

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::UserWarning")


def _pdf(*pages: Sequence[str]) -> bytes:
    """A valid PDF with the given lines on each page, top to bottom (no PDF library needed)."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", ""]
    kids = []

    for lines in pages:
        body = " ".join(f"({line}) Tj 0 -16 Td" for line in lines)
        stream = f"BT /F1 12 Tf 20 760 Td {body} ET".encode()
        content_id = len(objects) + 2
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents {content_id} 0 R /Resources << /Font << /F1 {content_id + 1} 0 R >> >> >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream.decode()}\nendstream")
        objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        kids.append(f"{content_id - 1} 0 R")

    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>"
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF".encode()
    return bytes(out)


_TOPICS = [
    "refunds",
    "delivery",
    "payments",
    "returns",
    "warranty",
    "sizes",
    "gift cards",
    "stores",
    "hours",
    "fees",
    "pickup",
    "contact",
]


def _body(n: int) -> list[str]:
    topic = _TOPICS[(n - 1) % len(_TOPICS)]
    return [f"Chapter on {topic}.", f"What to know about {topic} at Kola Market.", f"Ask a seller about {topic}."]


def _book(pages: int = 5) -> bytes:
    """Pages with a running header, three body lines and a page-number footer."""
    return _pdf(*[["Kola Market Handbook 2026", *_body(n), f"{n}"] for n in range(1, pages + 1)])


def _with_bookmarks(raw: bytes, marks: Sequence[tuple[str, int]]) -> bytes:
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    for page in PdfReader(io.BytesIO(raw)).pages:
        writer.add_page(page)
    for title, index in marks:
        writer.add_outline_item(title=title, page_number=index)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _scan(*texts: str) -> bytes:
    """A 'scanned' PDF: each page is only an image (no text layer)."""
    from PIL import Image, ImageDraw, ImageFont

    pictures = []
    for text in texts:
        picture = Image.new("RGB", (900, 300), "white")
        ImageDraw.Draw(picture).text((40, 100), text, fill="black", font=ImageFont.load_default(size=44))
        pictures.append(picture)
    out = io.BytesIO()
    pictures[0].save(out, format="PDF", save_all=True, append_images=pictures[1:], resolution=150)
    return out.getvalue()


# ---------------------------------------------------------------------- headers and footers
def test_running_headers_and_page_numbers_are_removed() -> None:
    pages = load_pdf(_book(5))
    assert [p.text for p in pages] == ["\n".join(_body(n)) for n in range(1, 6)]

    kept = load_pdf(_book(5), strip_repeated=False)
    assert all("Kola Market Handbook 2026" in p.text for p in kept)


def test_a_line_on_few_pages_is_kept() -> None:
    raw = _pdf(*[["Special notice" if n == 1 else "Plain start", *_body(n)] for n in range(1, 5)])
    assert load_pdf(raw)[0].text.startswith("Special notice")


def test_repeated_lines_need_three_pages_and_half_of_them() -> None:
    page = "Header\nalpha\nbeta\ngamma"
    assert _repeated_lines([page, page]) == frozenset()  # two pages: nothing is a running header
    others = [f"start {w}\nmiddle {w}\nend {w}" for w in ("one", "two", "three", "four")]
    assert _repeated_lines([page, page, *others]) == frozenset()  # on 2 of 6 pages
    footers = [f"{word}\nbeta\ngamma\nPage {n} of 4" for n, word in enumerate(["red", "green", "blue", "gold"], start=1)]
    assert _repeated_lines(footers) == frozenset({"bottom:page # of #"})


def test_only_lines_at_the_edges_are_removed() -> None:
    repeated = frozenset({"top:header"})
    middle = "a\nb\nc\nHeader\nd\ne\nf"
    assert _strip_repeated(middle, repeated) == middle  # the same words in the middle of a page stay
    assert _strip_repeated("Header\nbody\nmore\nend", repeated) == "body\nmore\nend"
    # a third of the lines at most on each side: "x" is not an edge line of a 3-line page, so it stays
    assert _strip_repeated("Header\nx\ny", frozenset({"top:header", "top:x", "bottom:y"})) == "x"


def test_stripping_never_empties_a_page() -> None:
    assert _strip_repeated("Head\nBody\nFoot", frozenset({"top:head", "bottom:foot"})) == "Body"
    lonely = "Head\nFoot\nHead"
    assert _strip_repeated(lonely, frozenset({"top:head", "bottom:head"})) == "Foot"
    assert _strip_repeated("Head", frozenset({"top:head"})) == "Head"  # a page is never emptied


def test_roman_page_numbers_count_as_page_numbers() -> None:
    raw = _pdf(*[[*_body(n), roman] for n, roman in enumerate(["i", "ii", "iii", "iv"], start=1)])
    assert [p.text for p in load_pdf(raw)] == ["\n".join(_body(n)) for n in range(1, 5)]


def test_invisible_characters_are_removed() -> None:
    assert _clean_pdf_text("soft\u00adware\u200b \ufeffok\x00") == "software ok"


# ---------------------------------------------------------------------- sections
def test_sections_come_from_bookmarks() -> None:
    raw = _with_bookmarks(
        _pdf(["Cover"], ["Intro text"], ["More intro", "Refunds start"], ["Refund rules"]),
        [("1 Introduction", 1), ("2 Refunds", 2)],
    )
    pages = {p.metadata["page"]: p.metadata for p in load_pdf(raw, strip_repeated=False)}

    assert "section" not in pages[1] and "section_starts" not in pages[1]
    assert "section" not in pages[2] and pages[2]["section_starts"] == "1 Introduction"
    assert pages[3]["section"] == "1 Introduction" and pages[3]["section_starts"] == "2 Refunds"  # the top is still the intro
    assert pages[4]["section"] == "2 Refunds" and "section_starts" not in pages[4]


def test_sections_can_be_turned_off_and_reach_chunks() -> None:
    raw = _with_bookmarks(_pdf(["Intro"], ["Refund rules"]), [("Intro", 0), ("Refunds", 1)])
    assert all("section" not in p.metadata for p in load_pdf(raw, sections=False))

    from orqestra.knowledge import HashingEmbedder, KnowledgeBase
    from orqestra.knowledge.stores import MemoryStore

    base = KnowledgeBase("sections", embedder=HashingEmbedder(), store=MemoryStore())
    base.add(load_pdf(raw, source="guide.pdf"))
    [hit] = base.search("refund rules", k=1, mode="keyword")
    assert hit.chunk.section == "Intro" and hit.chunk.page == 2


# ---------------------------------------------------------------------- page subsets and lazy reading
def test_a_subset_of_pages() -> None:
    assert [p.metadata["page"] for p in load_pdf(_book(6), pages=[5, 2, 2])] == [2, 5]
    assert [p.metadata["page"] for p in load_pdf(_book(6), pages=range(1, 4))] == [1, 2, 3]

    with pytest.raises(ValueError, match="pages 1 to 6"):
        load_pdf(_book(6), pages=[0, 7])


def test_iter_pdf_reads_lazily_and_matches_load_pdf() -> None:
    raw = _book(12)
    pages = iter_pdf(raw)
    assert isinstance(pages, types.GeneratorType)
    first = next(pages)
    assert first.metadata["page"] == 1 and first.text == "\n".join(_body(1))
    assert [p.text for p in [first, *pages]] == [p.text for p in load_pdf(raw)]


def test_iter_pdf_with_a_subset_and_no_text() -> None:
    assert [p.metadata["page"] for p in iter_pdf(_book(12), pages=range(9, 13))] == [9, 10, 11, 12]
    with pytest.raises(DocumentLoadError, match="no text layer"):
        list(iter_pdf(_pdf([], [])))


# ---------------------------------------------------------------------- OCR
def test_ocr_with_your_own_function() -> None:
    seen: list[bytes] = []

    def fake_ocr(image: bytes) -> str:
        seen.append(image)
        return f"text of image {len(seen)}"

    pages = load_pdf(_scan("one", "two"), ocr=fake_ocr)
    assert [p.text for p in pages] == ["text of image 1", "text of image 2"]
    assert all(p.metadata["ocr"] is True for p in pages)
    assert all(image.startswith(b"\x89PNG") for image in seen)


def test_a_scanned_pdf_without_ocr_says_how_to_read_it() -> None:
    with pytest.raises(DocumentLoadError, match='ocr="rapidocr"'):
        load_pdf(_scan("one"))
    with pytest.raises(DocumentLoadError, match="OCR found no text"):
        load_pdf(_scan("one"), ocr=lambda image: "")


def test_ocr_text_is_added_after_the_text_layer() -> None:
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    writer.add_page(PdfReader(io.BytesIO(_pdf(["Typed text"]))).pages[0])
    page = writer.pages[0]
    page.merge_page(PdfReader(io.BytesIO(_scan("picture"))).pages[0])
    out = io.BytesIO()
    writer.write(out)

    [only] = load_pdf(out.getvalue(), ocr=lambda image: "words in the picture")
    assert only.text == "Typed text\n\nwords in the picture" and only.metadata["ocr"] is True


def test_unknown_ocr_is_refused() -> None:
    with pytest.raises(ValueError, match="ocr"):
        load_pdf(_book(1), ocr="tesseract")  # type: ignore[arg-type]


def test_rapidocr_missing_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def no_rapidocr(name: str, *args: object, **kwargs: object) -> object:
        if name == "rapidocr_onnxruntime":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", no_rapidocr)
    with pytest.raises(ProviderNotInstalledError, match=r"orqestra\[ocr\]"):
        load_pdf(_book(1), ocr="rapidocr")


def test_rapidocr_reads_a_scanned_page() -> None:
    pytest.importorskip("rapidocr_onnxruntime", exc_type=ImportError)  # also skips where OpenCV cannot load
    [page] = load_pdf(_scan("Returns within 14 days"), ocr="rapidocr")
    assert "14 days" in page.text and page.metadata["ocr"] is True


# ---------------------------------------------------------------------- web addresses and defaults
def test_load_pdf_from_a_web_address() -> None:
    from orqestra.toolkit.testing import offline

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=_book(3), headers={"content-type": "application/pdf"})

    with offline(handler):
        pages = load_pdf("https://shop.example/handbook.pdf", pages=[2])

    assert [(p.source, p.metadata["page"], p.title) for p in pages] == [("https://shop.example/handbook.pdf", 2, "handbook.pdf")]


def test_load_uses_the_same_reader(tmp_path: object) -> None:
    from pathlib import Path

    path = Path(str(tmp_path)) / "book.pdf"
    path.write_bytes(_book(4))
    assert [d.text for d in load(path)] == [d.text for d in load_pdf(path)]
