"""Splitters: cut a document into chunks small enough to embed and to show a model.

    from orqestra.knowledge import split

    split.recursive(size=1000, overlap=150)          # the default: paragraphs, then lines, sentences, words
    split.by_sentence(size=800, overlap=100)         # whole sentences packed together
    split.by_heading(max_size=2000)                  # one chunk per Markdown section, labelled with its heading path
    split.markdown(size=1500)                        # Markdown structure: headings, code blocks, lists, paragraphs
    split.code("python", size=1500)                  # code: classes, functions, blocks (31 languages: split.languages())
    split.by_tokens(500, 50, encoding="cl100k_base") # sizes in model tokens (needs tiktoken), or any tokenizer
    split.semantic("openai:text-embedding-3-small")  # cut where the topic changes, found with embeddings
    split.by_characters(size=500, overlap=50)        # fixed windows
    split.whole()                                    # one chunk per document (short notes, FAQ entries)

What every splitter guarantees (and the tests check with random documents):

* ``piece.text == document[piece.start:piece.end]``: a search hit can be cited down to the character.
* No chunk is longer than ``size`` (measured with ``length``), unless a single word is.
* Every chunk adds text the previous one did not have, and together they cover all the text (whitespace aside).
* Overlap repeats whole parts (sentences, words), never half a word.

``size`` and ``overlap`` are measured with ``length`` (characters by default). ``split.tokens(...)`` gives a token
counter for any of them::

    split.recursive(size=300, overlap=40, length=split.tokens("cl100k_base"))

A splitter is any callable ``(text) -> list[Piece]`` with a ``name`` attribute; write your own the same way. One that
needs to call a model (``semantic``) also has ``async asplit(text) -> SplitResult``, which a knowledge base awaits.
Changing a knowledge base's splitter re-indexes each document on its next ``add``, because ``name`` is part of a
document's fingerprint.
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from orqestra.core.errors import ProviderNotInstalledError

if TYPE_CHECKING:
    from orqestra.core.usage import Usage
    from orqestra.knowledge.embed import EmbedderLike

__all__ = [
    "DEFAULT_SEPARATORS",
    "SENTENCE_END",
    "AsyncSplitter",
    "Piece",
    "SemanticSplitter",
    "SplitResult",
    "Splitter",
    "ThresholdKind",
    "by_characters",
    "by_heading",
    "by_sentence",
    "by_tokens",
    "code",
    "languages",
    "markdown",
    "recursive",
    "semantic",
    "tokens",
    "whole",
]

Separator = str | re.Pattern[str]
Length = Callable[[str], int]

# ------------------------------------------------------------------ sentences
#: Words that end with a full stop without ending a sentence ("Dr. Adeyemi", "e.g. rice").
_ABBREVIATIONS = (
    "Mr", "Mrs", "Ms", "Dr", "Prof", "Sr", "Jr", "St", "Mt", "No", "Nos", "Vol", "vs", "etc", "cf", "al", "Inc", "Ltd",
    "Co", "Corp", "Gov", "Gen", "Col", "Lt", "Sgt", "Capt", "Rev", "Hon", "Fig", "fig", "Eq", "approx", "dept", "est",
    "pp", "ed", "eds", "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept", "Oct", "Nov", "Dec", "Engr",
    "Alh", "Arc", "Barr", "Pst", "Ven",
)  # fmt: skip
_NOT_AFTER = "".join(f"(?<!\\b{re.escape(word)}\\.)" for word in _ABBREVIATIONS) + r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\b[ap]\.m\.)(?<!\b[A-Z]\.)"
#: The end of a sentence: ``.``, ``!``, ``?`` or ``…`` (and the Arabic, Devanagari and Ethiopic stops: ``؟ । ॥ ። ፧ ፨``)
#: with any closing quotes or brackets, then space; or a CJK stop (``。！？``), which needs no space. Not after a
#: common abbreviation or an initial ("J. K. Adebayo").
SENTENCE_END = re.compile(
    rf"(?:(?<=[.!?\u2026\u061f\u0964\u0965\u1362\u1367\u1368]){_NOT_AFTER}[\"'\u201d\u2019\u00bb)\]]*\s+)|(?:(?<=[\u3002\uff01\uff1f])\s*)"
)
#: Paragraphs, then lines, then sentences, then words, then characters.
DEFAULT_SEPARATORS: tuple[Separator, ...] = ("\n\n", "\n", SENTENCE_END, " ", "")


@dataclass(frozen=True, slots=True)
class Piece:
    """A chunk's text and where it sits in the document, so that ``text == document[start:end]``.

    Attributes:
        text: The chunk.
        start: Its first character's position.
        end: The position just after its last character.
        heading: The heading path above it (``"Refunds > Damaged items"``), when the splitter knows it.
    """

    text: str
    start: int
    end: int
    heading: str | None = None


@dataclass(frozen=True, slots=True)
class SplitResult:
    """What an async splitter returns.

    Attributes:
        pieces: The chunks, in order.
        usage: What any model calls used, or None.
    """

    pieces: list[Piece]
    usage: Usage | None = None


@runtime_checkable
class Splitter(Protocol):
    """The interface for cutting a text into pieces.

    Any callable ``(text) -> list[Piece]`` with a ``name`` works. A knowledge base re-indexes documents when the
    name changes, so include your settings in it.
    """

    name: str

    def __call__(self, text: str) -> list[Piece]: ...


@runtime_checkable
class AsyncSplitter(Protocol):
    """A splitter that calls a model, such as an embedding model, to decide where to cut.

    A knowledge base awaits its ``asplit`` and adds the cost to the result of ``add``.
    """

    name: str

    async def asplit(self, text: str) -> SplitResult:
        """Cut ``text`` into pieces.

        Args:
            text: The document.

        Returns:
            A ``SplitResult``.
        """
        ...


# ------------------------------------------------------------------ the machinery
def _check(size: int, overlap: int) -> None:
    if size < 1:
        raise ValueError(f"size must be at least 1, not {size}.")

    if overlap < 0 or overlap >= size:
        raise ValueError(f"overlap must be at least 0 and smaller than size ({size}), not {overlap}.")


def _trimmed(text: str, start: int, end: int, heading: str | None = None) -> Piece | None:
    """The piece without surrounding whitespace, or ``None`` when nothing is left."""
    while start < end and text[start].isspace():
        start += 1

    while end > start and text[end - 1].isspace():
        end -= 1

    return Piece(text[start:end], start, end, heading) if end > start else None


def _inside(position: int, protected: Sequence[tuple[int, int]]) -> bool:
    return any(start < position < end for start, end in protected)


def _cut(
    text: str, start: int, end: int, separator: Separator, keep: Literal["end", "start"] = "end", protected: Sequence[tuple[int, int]] = ()
) -> list[tuple[int, int]]:
    """Positions of the parts of ``text[start:end]`` cut at each separator. With ``keep="end"`` the separator stays
    with the part before it; with ``"start"`` it begins the part after it. No cut falls inside ``protected``."""
    if separator == "":
        return [(i, i + 1) for i in range(start, end)]

    matches: list[tuple[int, int]] = []

    if isinstance(separator, str):
        found = text.find(separator, start, end)

        while found >= 0:
            matches.append((found, found + len(separator)))
            found = text.find(separator, found + max(len(separator), 1), end)
    else:
        matches = [(m.start(), m.end()) for m in separator.finditer(text, start, end)]

    bounds: list[tuple[int, int]] = []
    position = start

    for match_start, match_end in matches:
        cut = match_end if keep == "end" else match_start

        if cut <= position or cut >= end or _inside(cut, protected):
            continue

        bounds.append((position, cut))
        position = cut

    if position < end:
        bounds.append((position, end))

    return [b for b in bounds if b[1] > b[0]]


def _contains(text: str, start: int, end: int, separator: Separator) -> bool:
    if separator == "":
        return True

    if isinstance(separator, str):
        return text.find(separator, start, end) >= 0

    return separator.search(text, start, end) is not None


def _atoms(
    text: str,
    start: int,
    end: int,
    size: int,
    separators: Sequence[Separator],
    length: Length,
    keep: Literal["end", "start"] = "end",
    protected: Sequence[tuple[int, int]] = (),
    structural: int = 0,
) -> list[tuple[int, int]]:
    """Cut ``text[start:end]`` into parts no longer than ``size``, using the coarsest separator that works. The first
    ``structural`` separators never cut inside ``protected`` spans (code blocks); finer ones may, to fit ``size``."""
    if length(text[start:end]) <= size:
        return [(start, end)]

    for index, separator in enumerate(separators):
        if not _contains(text, start, end, separator):
            continue

        guard = protected if index < structural else ()
        cuts = _cut(text, start, end, separator, keep, guard)

        if len(cuts) < 2 and separator != "":  # the separator was only inside protected text: try the next one
            continue

        parts: list[tuple[int, int]] = []

        for part_start, part_end in cuts:
            if length(text[part_start:part_end]) <= size or separator == "":
                parts.append((part_start, part_end))
            else:
                parts.extend(_atoms(text, part_start, part_end, size, separators[index + 1 :], length, keep, protected, max(structural - index - 1, 0)))

        return parts

    return [(start, end)]  # no separator left: keep it whole rather than lose text


def _pack(text: str, atoms: list[tuple[int, int]], size: int, overlap: int, length: Length, heading: str | None = None) -> list[Piece]:
    """Join neighbouring parts into chunks of at most ``size``, repeating up to ``overlap`` at each boundary."""
    pieces: list[Piece] = []
    first = 0

    def measure(start: int, end: int) -> int:  # what the chunk will hold: surrounding whitespace is trimmed off
        return length(text[start:end].strip())

    while first < len(atoms):
        last = first

        while last + 1 < len(atoms) and measure(atoms[first][0], atoms[last + 1][1]) <= size:
            last += 1

        piece = _trimmed(text, atoms[first][0], atoms[last][1], heading)

        if piece is not None and (not pieces or piece.end > pieces[-1].end):  # the new part may be only whitespace
            pieces.append(piece)

        if last + 1 >= len(atoms):
            break

        # Step back over parts that fit in the overlap, but only as far as still leaves room for the next new part:
        # every chunk then ends later than the one before, and none repeats another.
        following = last + 1

        while (
            following - 1 > first
            and measure(atoms[following - 1][0], atoms[last][1]) <= overlap
            and measure(atoms[following - 1][0], atoms[last + 1][1]) <= size
        ):
            following -= 1

        first = following

    return pieces


def _measure(length: Length) -> Length:
    """``length`` with its results remembered for one split (a tokenizer is slow; the packer measures spans often)."""
    return length if length is len else functools.lru_cache(maxsize=16_384)(length)


def _name(length: Length) -> str:
    return "chars" if length is len else getattr(length, "__name__", type(length).__name__)


def _describe(separators: Sequence[Separator]) -> str:
    return "|".join(s.pattern if isinstance(s, re.Pattern) else repr(s) for s in separators)


class _Recursive:
    def __init__(
        self,
        size: int,
        overlap: int,
        separators: Sequence[Separator],
        length: Length,
        name: str,
        *,
        keep: Literal["end", "start"] = "end",
        protect: Callable[[str], list[tuple[int, int]]] | None = None,
        structural: int = 0,
    ) -> None:
        _check(size, overlap)

        if keep not in ("end", "start"):
            raise ValueError(f"keep must be 'end' or 'start', not {keep!r}.")

        self.size = size
        self.overlap = overlap
        self.separators = tuple(separators)
        self.length = length
        self.keep: Literal["end", "start"] = keep
        self.protect = protect
        self.structural = structural
        self.name = name

    def split_span(self, text: str, start: int, end: int, heading: str | None = None, length: Length | None = None) -> list[Piece]:
        measure = length or _measure(self.length)
        protected = self.protect(text) if self.protect is not None else []
        atoms = _atoms(text, start, end, self.size, self.separators, measure, self.keep, protected, self.structural)

        return _pack(text, atoms, self.size, self.overlap, measure, heading)

    def __call__(self, text: str) -> list[Piece]:
        if not text.strip():
            return []

        return self.split_span(text, 0, len(text))

    def __repr__(self) -> str:
        return self.name


# ------------------------------------------------------------------ general text
def recursive(
    size: int = 1000,
    overlap: int = 150,
    *,
    separators: Sequence[Separator] = DEFAULT_SEPARATORS,
    keep: Literal["end", "start"] = "end",
    length: Length = len,
) -> Splitter:
    """Cut at paragraphs, then lines, sentences, words and finally characters, only as far as needed to fit ``size``,
    then pack neighbouring parts together.

    This is the default splitter, and the right first choice for most text.

    Args:
        size: The longest chunk, in ``length`` units.
        overlap: How much of the end of a chunk the next one repeats.
        separators: Where to cut, coarsest first: strings or compiled patterns. End with ``""`` to allow cutting
            anywhere as a last resort.
        keep: Whether a separator ends the part before it (``"end"``) or starts the part after it (``"start"``,
            for separators such as ``"\\nclass "``).
        length: How to measure size. Characters by default; ``split.tokens(...)`` counts tokens.

    Returns:
        A splitter.

    Raises:
        ValueError: ``size``, ``overlap`` or ``keep`` is out of range.

    Example:
        ```python
        from orqestra.knowledge import split

        cut = split.recursive(size=40, overlap=0)
        [piece.text for piece in cut("First point here.\\n\\nSecond point follows it.")]
        # ['First point here.', 'Second point follows it.']
        ```
    """
    return _Recursive(
        size,
        overlap,
        separators,
        length,
        f"recursive(size={size}, overlap={overlap}, separators={_describe(separators)}, keep={keep}, length={_name(length)})"
        if keep != "end"
        else f"recursive(size={size}, overlap={overlap}, separators={_describe(separators)}, length={_name(length)})",
        keep=keep,
    )


def by_sentence(size: int = 1000, overlap: int = 150, *, length: Length = len) -> Splitter:
    """Pack whole sentences together up to ``size``.

    Sentence ends are found after ``. ! ?`` and the ellipsis (not after "Dr.", "e.g." or an initial) and after the
    Arabic, Devanagari, Ethiopic and CJK stops. A sentence longer than ``size`` is cut at words.

    Args:
        size: The longest chunk.
        overlap: How much each chunk repeats of the one before.
        length: How to measure size.

    Returns:
        A splitter.

    Raises:
        ValueError: ``size`` or ``overlap`` is out of range.
    """
    return _Recursive(size, overlap, (SENTENCE_END, " ", ""), length, f"by_sentence(size={size}, overlap={overlap}, length={_name(length)})")


def by_characters(size: int = 1000, overlap: int = 0) -> Splitter:
    """Fixed windows of ``size`` characters, each starting ``size - overlap`` after the one before.

    It may cut in the middle of a word; prefer ``recursive`` for prose.

    Args:
        size: The window length.
        overlap: Characters shared by neighbouring windows.

    Returns:
        A splitter.

    Raises:
        ValueError: ``size`` or ``overlap`` is out of range.
    """
    _check(size, overlap)

    class _Windows:
        name = f"by_characters(size={size}, overlap={overlap})"

        def __call__(self, text: str) -> list[Piece]:
            step = size - overlap
            pieces: list[Piece] = []

            for start in range(0, max(len(text) - overlap, 1), step):
                piece = _trimmed(text, start, min(start + size, len(text)))

                if piece is not None and (not pieces or piece.end > pieces[-1].end):  # skip windows that add only spaces
                    pieces.append(piece)

            return pieces

    return _Windows()


def whole() -> Splitter:
    """Keep the whole document as one chunk, for short texts such as FAQ entries and product descriptions.

    Returns:
        A splitter.
    """

    class _Whole:
        name = "whole()"

        def __call__(self, text: str) -> list[Piece]:
            piece = _trimmed(text, 0, len(text))

            return [piece] if piece else []

    return _Whole()


# ------------------------------------------------------------------ tokens
def tokens(encoding: str | Any = "cl100k_base") -> Length:
    """Make a token counter to use as a splitter's ``length``.

    Args:
        encoding: A tiktoken encoding (``"cl100k_base"``, ``"o200k_base"``) or an OpenAI model name, which needs
            ``pip install tiktoken``; or any tokenizer with ``encode(text)``, such as a Hugging Face tokenizer.

    Returns:
        A function from text to its number of tokens.

    Raises:
        ProviderNotInstalledError: A name was given and tiktoken is not installed.
        TypeError: The object has no ``encode`` method.

    Example:
        ```python
        from orqestra.knowledge import split

        cut = split.recursive(size=300, overlap=40, length=split.tokens("cl100k_base"))
        ```
    """
    if isinstance(encoding, str):
        try:
            import tiktoken  # type: ignore[import-not-found, unused-ignore]
        except ImportError as exc:
            raise ProviderNotInstalledError(
                "Counting tokens by encoding name needs tiktoken. Install it with: pip install tiktoken "
                "(or pass any tokenizer with an encode() method).",
                provider="tiktoken",
                package="tiktoken",
            ) from exc

        try:
            coder = tiktoken.get_encoding(encoding)
        except ValueError:
            coder = tiktoken.encoding_for_model(encoding)

        def count(text: str) -> int:
            return len(coder.encode(text, disallowed_special=()))

        count.__name__ = f"tokens:{encoding}"

        return count

    if not callable(getattr(encoding, "encode", None)):
        raise TypeError("encoding must be a tiktoken encoding name or a tokenizer with an encode(text) method.")

    label = getattr(encoding, "name_or_path", None) or type(encoding).__name__

    def count_with(text: str) -> int:
        try:
            return len(encoding.encode(text, add_special_tokens=False))
        except TypeError:
            return len(encoding.encode(text))

    count_with.__name__ = f"tokens:{label}"

    return count_with


def by_tokens(size: int = 500, overlap: int = 50, *, encoding: str | Any = "cl100k_base", separators: Sequence[Separator] = DEFAULT_SEPARATORS) -> Splitter:
    """``recursive`` with sizes measured in model tokens, so chunks fit a token budget.

    Args:
        size: The longest chunk, in tokens.
        overlap: Tokens each chunk repeats of the one before.
        encoding: See ``tokens``.
        separators: Where to cut, coarsest first.

    Returns:
        A splitter.

    Raises:
        ProviderNotInstalledError: tiktoken is needed and not installed.
    """
    return recursive(size, overlap, separators=separators, length=tokens(encoding))


# ------------------------------------------------------------------ Markdown
_FENCE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})[^\n]*\n.*?(?:^[ \t]{0,3}\1[ \t]*$|\Z)", re.MULTILINE | re.DOTALL)
_FRONT_MATTER = re.compile(r"\A---[ \t]*\n.*?\n(?:---|\.\.\.)[ \t]*(?:\n|\Z)", re.DOTALL)
_ATX = re.compile(r"^[ \t]{0,3}(#{1,6})[ \t]+(.+?)[ \t#]*$", re.MULTILINE)
_SETEXT = re.compile(r"^(?P<title>[ \t]{0,3}\S[^\n]*)\n[ \t]{0,3}(?P<rule>=+|-+)[ \t]*$", re.MULTILINE)
_LIST_ITEM = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]")


def _code_blocks(text: str) -> list[tuple[int, int]]:
    """Spans no structural cut may fall in: fenced code blocks and YAML front matter."""
    spans = [(m.start(), m.end()) for m in _FENCE.finditer(text)]
    front = _FRONT_MATTER.match(text)

    return [(front.start(), front.end()), *spans] if front else spans


def _headings(text: str, levels: int) -> list[tuple[int, int, str]]:
    """``(position, depth, title)`` of each Markdown heading: ``#`` headings and underlined (setext) ones, outside
    code blocks and front matter."""
    blocked = _code_blocks(text)
    found: list[tuple[int, int, str]] = []

    for match in _ATX.finditer(text):
        if len(match.group(1)) <= levels and not any(s <= match.start() < e for s, e in blocked):
            found.append((match.start(), len(match.group(1)), match.group(2).strip()))

    for match in _SETEXT.finditer(text):
        depth = 1 if match.group("rule").startswith("=") else 2
        title = match.group("title").strip()
        before = text[: match.start()]

        if (
            depth > levels
            or any(s <= match.start() < e for s, e in blocked)
            or _ATX.match(title)
            or _LIST_ITEM.match(title)
            or title.startswith((">", "|"))
            or (before and not before.endswith("\n\n") and before.strip() != "")  # a paragraph's last line is not a heading
        ):
            continue

        found.append((match.start(), depth, title))

    return sorted(found)


def by_heading(max_size: int = 2000, overlap: int = 150, *, levels: int = 6, length: Length = len) -> Splitter:
    """One chunk per Markdown section, each labelled with its heading path, such as ``"Refunds > Damaged items"``.

    It understands ``#`` headings and underlined (``===``, ``---``) ones. A ``#`` inside a fenced code block is
    not a heading, and YAML front matter is not a section. Text before the first heading is its own section. A
    section longer than ``max_size`` is split further by ``markdown``'s rules.

    Args:
        max_size: The longest chunk.
        overlap: Repetition between the parts of an over-long section.
        levels: The deepest heading level that starts a new chunk, 1 to 6.
        length: How to measure size.

    Returns:
        A splitter.

    Raises:
        ValueError: A setting is out of range.

    Example:
        ```python
        from orqestra.knowledge import split

        pieces = split.by_heading()("# Refunds\\n\\nAsk within 14 days.\\n\\n## Damaged items\\n\\nSend a photo.")
        [piece.heading for piece in pieces]        # ['Refunds', 'Refunds > Damaged items']
        ```
    """
    _check(max_size, overlap)

    if not 1 <= levels <= 6:
        raise ValueError("levels must be between 1 and 6.")

    spec = _LANGUAGES["markdown"]
    inner = _Recursive(max_size, overlap, (*spec[0], *spec[1]), length, "", protect=_code_blocks, structural=len(spec[0]))

    class _Headings:
        name = f"by_heading(max_size={max_size}, overlap={overlap}, levels={levels}, length={_name(length)})"

        def __call__(self, text: str) -> list[Piece]:
            marks = _headings(text, levels)
            bounds = [0, *(position for position, _, _ in marks), len(text)]
            path: list[tuple[int, str]] = []
            pieces: list[Piece] = []
            measure = _measure(length)

            for index in range(len(bounds) - 1):
                start, end = bounds[index], bounds[index + 1]

                if index > 0:
                    _, depth, title = marks[index - 1]
                    path = [(d, t) for d, t in path if d < depth] + [(depth, title)]

                heading = " > ".join(t for _, t in path) or None

                if measure(text[start:end]) <= max_size:
                    piece = _trimmed(text, start, end, heading)
                    pieces.extend([piece] if piece else [])
                else:
                    pieces.extend(inner.split_span(text, start, end, heading, measure))

            return pieces

    return _Headings()


# ------------------------------------------------------------------ code and structured text
def _before(*keywords: str, indent: bool = False, flags: int = 0) -> re.Pattern[str]:
    """A cut at the newline before a line that starts with one of ``keywords`` (indented lines too with ``indent``)."""
    lead = r"[ \t]*" if indent else ""

    return re.compile(rf"\n(?={lead}(?:{'|'.join(keywords)}))", flags)


def _blank_before(*keywords: str, indent: bool = False, flags: int = 0) -> re.Pattern[str]:
    """A cut at a blank line before a line that starts with one of ``keywords``: keeps a doc comment or decorator
    written right above a definition together with it."""
    lead = r"[ \t]*" if indent else ""

    return re.compile(rf"\n[ \t]*\n(?={lead}(?:{'|'.join(keywords)}))", flags)


_C_COMMENT = (r"/\*\*?", r"//")
_TAIL: tuple[Separator, ...] = ("\n\n", "\n", " ", "")


def _brace(top: Sequence[str], blocks: Sequence[str], comments: Sequence[str] = _C_COMMENT) -> tuple[tuple[Separator, ...], tuple[Separator, ...]]:
    """Separators for a C-like language: declarations after a blank line (with their comments), declarations on any
    line, then blocks, then the plain ones."""
    return (
        (_blank_before(*comments, *top), _before(*top), _blank_before(*blocks, indent=True), _before(*blocks, indent=True)),
        _TAIL,
    )


_W = r"\b"  # keyword must end at a word boundary
_LANGUAGES: dict[str, tuple[tuple[Separator, ...], tuple[Separator, ...]]] = {
    "python": (
        (
            _blank_before(r"class\s", r"@", r"(?:async\s+)?def\s"),
            _blank_before(r"@", r"(?:async\s+)?def\s", indent=True),
            _before(r"(?:async\s+)?def\s", r"class\s"),
            _blank_before(r"if\s", r"for\s", r"while\s", r"with\s", r"try:", indent=True),
        ),
        _TAIL,
    ),
    "javascript": _brace(
        [rf"(?:export\s+)?(?:default\s+)?(?:async\s+)?function{_W}", rf"(?:export\s+)?(?:default\s+)?class{_W}", rf"(?:export\s+)?(?:const|let|var){_W}"],
        [rf"if{_W}", rf"for{_W}", rf"while{_W}", rf"switch{_W}", rf"case{_W}", rf"default{_W}", rf"try{_W}"],
    ),
    "typescript": _brace(
        [
            rf"(?:export\s+)?(?:default\s+)?(?:async\s+)?function{_W}",
            rf"(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class{_W}",
            rf"(?:export\s+)?(?:interface|type|enum|namespace|declare){_W}",
            rf"(?:export\s+)?(?:const|let|var){_W}",
        ],
        [rf"if{_W}", rf"for{_W}", rf"while{_W}", rf"switch{_W}", rf"case{_W}", rf"default{_W}", rf"try{_W}"],
    ),
    "java": _brace(
        [r"(?:public|protected|private|static|final|abstract|sealed)\s", rf"(?:class|interface|enum|record){_W}", r"@"],
        [rf"if{_W}", rf"for{_W}", rf"while{_W}", rf"switch{_W}", rf"case{_W}", rf"try{_W}"],
    ),
    "kotlin": _brace(
        [r"(?:public|protected|private|internal|open|data|sealed|abstract|override|suspend)\s", rf"(?:class|object|interface|fun|val|var|companion){_W}", r"@"],
        [rf"if{_W}", rf"for{_W}", rf"while{_W}", rf"when{_W}", rf"try{_W}"],
    ),
    "scala": _brace(
        [rf"(?:case\s+)?(?:class|object|trait|def|val|var|given|enum){_W}", r"(?:private|protected|final|sealed|implicit|override)\s"],
        [rf"if{_W}", rf"for{_W}", rf"while{_W}", rf"match{_W}", rf"case{_W}"],
    ),
    "go": _brace([rf"func{_W}", rf"type{_W}", rf"var{_W}", rf"const{_W}"], [rf"if{_W}", rf"for{_W}", rf"switch{_W}", rf"select{_W}", rf"case{_W}"]),
    "rust": _brace(
        [rf"(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn{_W}", rf"(?:pub\s+)?(?:struct|enum|trait|impl|mod|const|static|type|union){_W}", rf"impl{_W}", r"#\[", r"macro_rules!"],
        [rf"if{_W}", rf"for{_W}", rf"while{_W}", rf"loop{_W}", rf"match{_W}", rf"let{_W}"],
    ),
    "c": _brace(
        [r"#(?:include|define|if|ifdef|ifndef)", rf"(?:static\s+|extern\s+|inline\s+)*(?:void|int|char|float|double|long|short|unsigned|signed|bool|size_t|struct|enum|union|typedef){_W}"],
        [rf"if{_W}", rf"for{_W}", rf"while{_W}", rf"do{_W}", rf"switch{_W}", rf"case{_W}"],
    ),
    "cpp": _brace(
        [
            rf"(?:template|namespace|class|struct|enum|union|using|typedef){_W}",
            r"#(?:include|define|if|ifdef|ifndef|pragma)",
            rf"(?:static\s+|inline\s+|virtual\s+|constexpr\s+|extern\s+)*(?:void|int|char|float|double|long|short|unsigned|bool|auto|std::\w+){_W}",
        ],
        [rf"if{_W}", rf"for{_W}", rf"while{_W}", rf"do{_W}", rf"switch{_W}", rf"case{_W}", rf"try{_W}"],
    ),
    "csharp": _brace(
        [r"(?:public|private|protected|internal|static|sealed|abstract|partial|async|override|virtual)\s", rf"(?:namespace|class|interface|struct|enum|record|delegate){_W}", r"\["],
        [rf"if{_W}", rf"for{_W}", rf"foreach{_W}", rf"while{_W}", rf"switch{_W}", rf"case{_W}", rf"try{_W}", rf"using{_W}"],
    ),
    "php": _brace(
        [rf"(?:abstract\s+|final\s+)?(?:class|interface|trait|enum|function|namespace){_W}", r"(?:public|private|protected|static)\s"],
        [rf"if{_W}", rf"foreach{_W}", rf"for{_W}", rf"while{_W}", rf"do{_W}", rf"switch{_W}", rf"case{_W}", rf"try{_W}"],
        (r"/\*\*?", r"//", r"#"),
    ),
    "swift": _brace(
        [rf"(?:public\s+|private\s+|internal\s+|fileprivate\s+|open\s+|final\s+|static\s+)*(?:func|class|struct|enum|extension|protocol|actor|init){_W}", r"@"],
        [rf"if{_W}", rf"guard{_W}", rf"for{_W}", rf"while{_W}", rf"repeat{_W}", rf"switch{_W}", rf"case{_W}", rf"do{_W}"],
    ),
    "dart": _brace(
        [rf"(?:abstract\s+)?(?:class|mixin|extension|enum|typedef){_W}", rf"(?:void|Future|Stream|final|const|var|static|late){_W}", r"@"],
        [rf"if{_W}", rf"for{_W}", rf"while{_W}", rf"switch{_W}", rf"case{_W}", rf"try{_W}"],
    ),
    "solidity": _brace(
        [rf"(?:pragma|import|using|contract|interface|library|abstract|constructor|function|event|modifier|error|struct|enum|type){_W}"],
        [rf"if{_W}", rf"for{_W}", rf"while{_W}", rf"do{_W}", rf"emit{_W}", rf"require{_W}"],
    ),
    "ruby": (
        (_blank_before(r"#", rf"(?:class|module|def){_W}"), _before(rf"(?:class|module|def){_W}"), _before(rf"def{_W}", indent=True), _before(rf"(?:if|unless|while|until|case|begin){_W}", indent=True)),
        _TAIL,
    ),
    "elixir": (
        (
            _blank_before(r"@", rf"(?:defmodule|defprotocol|defimpl){_W}", indent=True),
            _before(rf"(?:defmodule|defprotocol|defimpl){_W}", indent=True),
            _blank_before(r"@", rf"(?:def|defp|defmacro|defmacrop|defstruct|defguard){_W}", indent=True),
            _before(rf"(?:def|defp|defmacro|defmacrop){_W}", indent=True),
        ),
        _TAIL,
    ),
    "lua": (
        (_blank_before(r"--", rf"(?:local\s+)?function{_W}"), _before(rf"(?:local\s+)?function{_W}", rf"local{_W}"), _before(rf"(?:if|for|while|repeat){_W}", indent=True)),
        _TAIL,
    ),
    "perl": ((_blank_before(r"#", rf"(?:sub|package){_W}"), _before(rf"(?:sub|package){_W}"), _before(rf"(?:if|unless|foreach|for|while){_W}", indent=True)), _TAIL),
    "haskell": (
        (_before(rf"(?:module|import|data|newtype|type|class|instance){_W}"), _blank_before(r"--", r"[a-z_][\w']*\s*::"), _before(r"[a-z_][\w']*\s*::"), _before(rf"(?:where|let|case){_W}", indent=True)),
        _TAIL,
    ),
    "r": (
        (_blank_before(r"#", r"[\w.]+\s*(?:<-|=)\s*function"), _before(r"[\w.]+\s*(?:<-|=)\s*function"), _before(rf"(?:if|for|while|repeat){_W}", indent=True)),
        _TAIL,
    ),
    "shell": (
        (_blank_before(r"#", r"(?:function\s+)?[\w-]+\s*\(\)", rf"function{_W}"), _before(r"(?:function\s+)?[\w-]+\s*\(\)", rf"function{_W}"), _before(rf"(?:if|for|while|until|case){_W}", indent=True)),
        _TAIL,
    ),
    "powershell": (
        (_blank_before(r"#", r"<#", rf"(?:function|filter|class|workflow){_W}", flags=re.IGNORECASE), _before(rf"(?:function|filter|class|param){_W}", flags=re.IGNORECASE), _before(rf"(?:if|foreach|for|while|switch|try){_W}", indent=True, flags=re.IGNORECASE)),
        _TAIL,
    ),
    "sql": (
        (
            _blank_before(r"--", rf"(?:CREATE|ALTER|DROP|INSERT|UPDATE|DELETE|SELECT|WITH|MERGE|GRANT|BEGIN){_W}", flags=re.IGNORECASE),
            _before(rf"(?:CREATE|ALTER|DROP|INSERT|UPDATE|DELETE|SELECT|WITH|MERGE|GRANT|BEGIN){_W}", flags=re.IGNORECASE),
            _before(rf"(?:FROM|WHERE|JOIN|LEFT|RIGHT|INNER|GROUP|ORDER|HAVING|UNION|LIMIT){_W}", indent=True, flags=re.IGNORECASE),
        ),
        _TAIL,
    ),
    "protobuf": ((_blank_before(r"//", rf"(?:message|service|enum|extend|oneof|option|import|syntax|package){_W}"), _before(rf"(?:message|service|enum|rpc|oneof|option){_W}", indent=True)), _TAIL),
    "markdown": (
        (
            re.compile(r"\n(?=[ \t]{0,3}#[ \t])"),
            re.compile(r"\n(?=[ \t]{0,3}##[ \t])"),
            re.compile(r"\n(?=[ \t]{0,3}###[ \t])"),
            re.compile(r"\n(?=[ \t]{0,3}####[ \t])"),
            re.compile(r"\n(?=[ \t]{0,3}#####[ \t])"),
            re.compile(r"\n(?=[ \t]{0,3}######[ \t])"),
            re.compile(r"\n(?=[ \t]{0,3}(?:```|~~~))"),
            re.compile(r"\n(?=[ \t]{0,3}(?:\*\*\*+|---+|___+)[ \t]*\n)"),
            "\n\n",
        ),
        ("\n", SENTENCE_END, " ", ""),
    ),
    "latex": (
        (
            re.compile(r"\n(?=\\(?:part|chapter)\*?\{)"),
            re.compile(r"\n(?=\\section\*?\{)"),
            re.compile(r"\n(?=\\subsection\*?\{)"),
            re.compile(r"\n(?=\\subsubsection\*?\{)"),
            re.compile(r"\n(?=\\(?:paragraph|subparagraph)\*?\{)"),
            re.compile(r"\n(?=\\begin\{(?:enumerate|itemize|description|list|quote|quotation|verse|verbatim|equation|align|figure|table)\*?\})"),
            re.compile(r"\n(?=[ \t]*\\item\b)"),
            "\n\n",
        ),
        ("\n", SENTENCE_END, " ", ""),
    ),
    "html": (
        (
            re.compile(r"(?=<(?:h1|h2)\b)", re.IGNORECASE),
            re.compile(r"(?=<(?:h3|h4|h5|h6)\b)", re.IGNORECASE),
            re.compile(r"(?=<(?:section|article|main|header|footer|nav|aside)\b)", re.IGNORECASE),
            re.compile(r"(?=<(?:div|table|ul|ol|dl|form|pre|blockquote|figure)\b)", re.IGNORECASE),
            re.compile(r"(?=<(?:p|li|tr|dt|dd|br)\b)", re.IGNORECASE),
        ),
        ("\n\n", "\n", SENTENCE_END, " ", ""),
    ),
    "rst": (
        (
            re.compile(r"\n(?=[^\n]+\n(?:=+|-+|~+|\^+|\*+|#+)[ \t]*\n)"),
            re.compile(r"\n(?=\.\. )"),
            "\n\n",
        ),
        ("\n", SENTENCE_END, " ", ""),
    ),
    "yaml": ((re.compile(r"\n(?=---)"), re.compile(r"\n(?=[^\s#-][^\n]*:)"), re.compile(r"\n(?=  [^\s#-][^\n]*:)"), re.compile(r"\n(?=[ \t]*- )")), _TAIL),
    "toml": ((re.compile(r"\n(?=\[\[?)"), re.compile(r"\n(?=[A-Za-z0-9_\"'-]+\s*=)")), _TAIL),
}
_ALIASES = {
    "py": "python", "js": "javascript", "jsx": "javascript", "mjs": "javascript", "ts": "typescript", "tsx": "typescript",
    "kt": "kotlin", "rs": "rust", "c++": "cpp", "cc": "cpp", "cxx": "cpp", "hpp": "cpp", "h": "c", "cs": "csharp",
    "c#": "csharp", "rb": "ruby", "ex": "elixir", "exs": "elixir", "pl": "perl", "hs": "haskell", "sh": "shell",
    "bash": "shell", "zsh": "shell", "ps1": "powershell", "proto": "protobuf", "md": "markdown", "tex": "latex",
    "htm": "html", "yml": "yaml", "sol": "solidity",
}  # fmt: skip


def languages() -> list[str]:
    """The languages ``code`` can split.

    ``code`` also accepts common aliases and file extensions, such as ``"py"``, ``"ts"``, ``"c++"`` and ``"md"``.

    Returns:
        Their names, sorted.
    """
    return sorted(_LANGUAGES)


def _language(name: str) -> str:
    key = name.lower().lstrip(".")
    key = _ALIASES.get(key, key)

    if key not in _LANGUAGES:
        raise ValueError(f"No splitter for {name!r}. Known: {', '.join(languages())} (and aliases such as py, ts, c++, md).")

    return key


def code(language: str, size: int = 1500, overlap: int = 150, *, length: Length = len) -> Splitter:
    """Cut source code or a markup format where its structure allows.

    Classes and functions come first, keeping a doc comment or decorator with the definition below it, then
    blocks, blank lines, lines and words. Also handles Markdown, LaTeX, HTML, reStructuredText, YAML and TOML.

    Args:
        language: One of ``split.languages()``, or an alias or file extension.
        size: The longest chunk.
        overlap: How much each chunk repeats of the one before.
        length: How to measure size.

    Returns:
        A splitter.

    Raises:
        ValueError: The language is unknown, or ``size`` or ``overlap`` is out of range.

    Example:
        ```python
        from orqestra.knowledge import split

        cut = split.code("python", size=800, overlap=0)
        ```
    """
    key = _language(language)
    structural, tail = _LANGUAGES[key]
    protect = _code_blocks if key == "markdown" else None

    return _Recursive(
        size,
        overlap,
        (*structural, *tail),
        length,
        f"code({key}, size={size}, overlap={overlap}, length={_name(length)})",
        protect=protect,
        structural=len(structural),
    )


def markdown(size: int = 1500, overlap: int = 150, *, length: Length = len) -> Splitter:
    """Cut Markdown at headings (largest first), code blocks, horizontal rules and paragraphs.

    A fenced code block or front matter is kept whole unless it alone is longer than ``size``. Use ``by_heading``
    instead to get one chunk per section, labelled with its heading path.

    Args:
        size: The longest chunk.
        overlap: How much each chunk repeats of the one before.
        length: How to measure size.

    Returns:
        A splitter.

    Raises:
        ValueError: ``size`` or ``overlap`` is out of range.
    """
    return code("markdown", size, overlap, length=length)


# ------------------------------------------------------------------ semantic
ThresholdKind = Literal["percentile", "std", "iqr", "gradient"]
_DEFAULT_AMOUNT: dict[str, float] = {"percentile": 95.0, "std": 3.0, "iqr": 1.5, "gradient": 95.0}


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)

    if not ordered:
        return 0.0

    rank = (len(ordered) - 1) * q / 100.0
    low, high = math.floor(rank), math.ceil(rank)

    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))

    return 1.0 - (dot / norm if norm else 0.0)


class SemanticSplitter:
    """A splitter that cuts where the topic changes, found with embeddings.

    Create it with ``semantic(...)``, which documents the settings. It is an ``AsyncSplitter``: a knowledge base
    awaits ``asplit``. Calling it directly also works, synchronously.
    """
    def __init__(
        self, embedder: EmbedderLike, threshold: ThresholdKind, amount: float | None, buffer: int, max_size: int, min_size: int, length: Length
    ) -> None:
        """Create the splitter. Use ``semantic(...)``, which has the defaults and describes each setting.

        Raises:
            ValueError: ``threshold``, ``buffer`` or ``min_size`` is out of range.
        """
        from orqestra.knowledge.embed import as_embedder

        if threshold not in _DEFAULT_AMOUNT:
            raise ValueError(f"threshold must be one of {sorted(_DEFAULT_AMOUNT)}, not {threshold!r}.")

        if buffer < 0:
            raise ValueError("buffer must be 0 or more.")

        if not 0 <= min_size < max_size:
            raise ValueError(f"min_size must be at least 0 and smaller than max_size ({max_size}).")

        self.embedder = as_embedder(embedder)
        self.threshold = threshold
        self.amount = _DEFAULT_AMOUNT[threshold] if amount is None else amount
        self.buffer = buffer
        self.max_size = max_size
        self.min_size = min_size
        self.length = length
        self._fallback = _Recursive(max_size, 0, DEFAULT_SEPARATORS, length, "")
        self.name = (
            f"semantic(embedder={self.embedder.name}, threshold={threshold}, amount={self.amount}, buffer={buffer}, "
            f"max_size={max_size}, min_size={min_size}, length={_name(length)})"
        )

    def _sentences(self, text: str) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []

        for paragraph_start, paragraph_end in _cut(text, 0, len(text), "\n\n"):
            for start, end in _cut(text, paragraph_start, paragraph_end, SENTENCE_END):
                piece = _trimmed(text, start, end)

                if piece is not None:
                    spans.append((piece.start, piece.end))

        return spans

    def _breakpoints(self, distances: list[float]) -> set[int]:
        if not distances:
            return set()

        if self.threshold == "percentile":
            limit = _percentile(distances, self.amount)
            values = distances
        elif self.threshold == "std":
            mean = sum(distances) / len(distances)
            spread = math.sqrt(sum((d - mean) ** 2 for d in distances) / len(distances))
            limit, values = mean + self.amount * spread, distances
        elif self.threshold == "iqr":
            q1, q3 = _percentile(distances, 25), _percentile(distances, 75)
            limit, values = q3 + self.amount * (q3 - q1), distances
        else:  # gradient: where the distance rises fastest, for texts whose topics shift gradually
            values = [distances[1] - distances[0]] if len(distances) == 1 else [
                (distances[min(i + 1, len(distances) - 1)] - distances[max(i - 1, 0)]) / (min(i + 1, len(distances) - 1) - max(i - 1, 0))
                for i in range(len(distances))
            ]
            limit = _percentile(values, self.amount)

        return {i for i, value in enumerate(values) if value > limit}

    async def asplit(self, text: str) -> SplitResult:
        """Cut ``text`` where the meaning changes.

        A text of fewer than three sentences is split by size instead, without calling the model.

        Args:
            text: The document.

        Returns:
            A ``SplitResult`` with the pieces and the embedding usage.
        """
        if not text.strip():
            return SplitResult([])

        sentences = self._sentences(text)

        if len(sentences) < 3:
            return SplitResult(self._fallback(text))

        windows = [
            text[sentences[max(0, i - self.buffer)][0] : sentences[min(len(sentences) - 1, i + self.buffer)][1]]
            for i in range(len(sentences))
        ]
        embedded = await self.embedder.embed(windows, purpose="document")
        distances = [_cosine_distance(embedded.vectors[i], embedded.vectors[i + 1]) for i in range(len(sentences) - 1)]
        cuts = self._breakpoints(distances)
        groups: list[tuple[int, int]] = []
        first = 0

        for index in range(len(sentences)):
            if index in cuts or index == len(sentences) - 1:
                groups.append((sentences[first][0], sentences[index][1]))
                first = index + 1

        measure = _measure(self.length)
        merged: list[tuple[int, int]] = []

        for start, end in groups:  # a group too small to stand alone joins the one before, if that still fits
            if merged and measure(text[merged[-1][0] : end]) <= self.max_size and (
                measure(text[start:end]) < self.min_size or measure(text[merged[-1][0] : merged[-1][1]]) < self.min_size
            ):
                merged[-1] = (merged[-1][0], end)
            else:
                merged.append((start, end))

        pieces: list[Piece] = []

        for start, end in merged:
            if measure(text[start:end]) <= self.max_size:
                piece = _trimmed(text, start, end)
                pieces.extend([piece] if piece else [])
            else:  # one topic longer than max_size: cut it the ordinary way
                pieces.extend(self._fallback.split_span(text, start, end, None, measure))

        return SplitResult(pieces, embedded.usage)

    def __call__(self, text: str) -> list[Piece]:
        from orqestra.llm.streaming import run_sync

        return run_sync(self.asplit(text)).pieces

    def __repr__(self) -> str:
        return self.name


def semantic(
    embedder: EmbedderLike,
    *,
    threshold: ThresholdKind = "percentile",
    amount: float | None = None,
    buffer: int = 1,
    max_size: int = 2000,
    min_size: int = 200,
    length: Length = len,
) -> SemanticSplitter:
    """Cut where the topic changes: each sentence is embedded with its neighbours, and a cut is made where one
    sentence's meaning is far from the next one's.

    It costs one embedding per sentence when a document is added, not again while it is unchanged. A knowledge
    base charges it to the run's budget and includes it in ``AddResult.cost_usd``. Best for long texts without
    headings: transcripts, reports and articles.

    Args:
        embedder: A model name or an ``Embedder``. It may differ from the knowledge base's.
        threshold: How a big change is recognised:

            * ``"percentile"``: distances above the ``amount`` percentile (default 95).
            * ``"std"``: ``amount`` standard deviations above the mean (default 3).
            * ``"iqr"``: ``amount`` interquartile ranges above the third quartile (default 1.5).
            * ``"gradient"``: where the distance rises fastest (default 95th percentile), for texts whose topics
              shift gradually.
        amount: The threshold's number, as above.
        buffer: Sentences on each side embedded with each sentence, to smooth out short ones.
        max_size: The longest chunk; a longer topic is split with ``recursive``.
        min_size: Shorter groups join their neighbour.
        length: How to measure size.

    Returns:
        A ``SemanticSplitter``.

    Raises:
        ValueError: A setting is out of range.

    Example:
        ```python
        from orqestra.knowledge import KnowledgeBase, split

        kb = KnowledgeBase(
            "talks",
            embedder="openai:text-embedding-3-small",
            split=split.semantic("openai:text-embedding-3-small"),
        )
        ```
    """
    return SemanticSplitter(embedder, threshold, amount, buffer, max_size, min_size, length)
