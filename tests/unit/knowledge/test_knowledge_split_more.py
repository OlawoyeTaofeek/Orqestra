"""Sentence boundaries, code and Markdown splitters, token sizes and semantic splitting."""

from __future__ import annotations

import random
from itertools import pairwise
from pathlib import Path

import pytest

from orqestra.errors import ProviderNotInstalledError
from orqestra.knowledge import FunctionEmbedder, KnowledgeBase, split
from orqestra.knowledge.split import SENTENCE_END, _cut
from orqestra.knowledge.stores import MemoryStore


def _sentences(text: str) -> list[str]:
    return [text[a:b].strip() for a, b in _cut(text, 0, len(text), SENTENCE_END)]


def _keeps_promises(text: str, pieces: list[split.Piece], size: int) -> None:
    for piece in pieces:
        assert text[piece.start : piece.end] == piece.text and piece.text.strip() == piece.text != ""
        assert len(piece.text) <= size

    assert all(b.end > a.end for a, b in pairwise(pieces))
    covered: set[int] = set()

    for piece in pieces:
        covered.update(range(piece.start, piece.end))

    assert all(i in covered for i, ch in enumerate(text) if not ch.isspace())


# ------------------------------------------------------------------ sentences
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Dr. Adeyemi met Mr. Okafor. They talked.", ["Dr. Adeyemi met Mr. Okafor.", "They talked."]),
        ("J. K. Bello wrote it. Then he left.", ["J. K. Bello wrote it.", "Then he left."]),
        ("Buy rice, e.g. ofada. Or beans.", ["Buy rice, e.g. ofada.", "Or beans."]),
        ("We open at 8 a.m. sharp. Come early.", ["We open at 8 a.m. sharp.", "Come early."]),
        ('He said "Stop!" Then he ran.', ['He said "Stop!"', "Then he ran."]),
        ("It costs 3.50 naira. Cheap.", ["It costs 3.50 naira.", "Cheap."]),
        ("Wait... (it works.) Done?", ["Wait...", "(it works.)", "Done?"]),
        ("我们走吧。好的！真的？", ["我们走吧。", "好的！", "真的？"]),
        ("ቤት ነው። ውሃ አለ።", ["ቤት ነው።", "ውሃ አለ።"]),
        ("هل أنت بخير؟ نعم", ["هل أنت بخير؟", "نعم"]),
        ("यह घर है। वह स्कूल है।", ["यह घर है।", "वह स्कूल है।"]),
    ],
)
def test_sentence_ends_are_found_in_many_scripts_and_not_after_abbreviations(text: str, expected: list[str]) -> None:
    assert _sentences(text) == expected


# ------------------------------------------------------------------ code
PYTHON = '''import os


@cached
def first(a):
    """Doc."""
    return a


class Shop:
    """A shop."""

    def open(self):
        return 1

    async def close(self):
        return 2
'''

JAVASCRIPT = """import x from "y";

/**
 * Adds two numbers.
 */
export function add(a, b) {
  return a + b;
}

// The shop.
class Shop {
  open() {
    if (this.ready) {
      return true;
    }
  }
}

const total = add(1, 2);
"""


def test_python_keeps_a_decorator_with_its_function_and_cuts_at_definitions() -> None:
    pieces = split.code("python", 60, 0)(PYTHON)
    starts = [p.text.splitlines()[0] for p in pieces]

    assert "@cached" in starts and "def first(a):" not in starts  # the decorator was not cut off
    assert "class Shop:" in starts
    _keeps_promises(PYTHON, pieces, 60)


def test_javascript_keeps_a_doc_comment_with_its_function() -> None:
    pieces = split.code("js", 100, 0)(JAVASCRIPT)
    texts = [p.text for p in pieces]

    assert any("/**\n * Adds two numbers." in t and "export function add" in t for t in texts)
    assert any(t.startswith("// The shop.") and "class Shop" in t for t in texts)
    _keeps_promises(JAVASCRIPT, pieces, 100)


@pytest.mark.parametrize("language", split.languages())
def test_every_language_keeps_the_promises(language: str) -> None:
    rng = random.Random(language)
    lines = [
        "def f(x):", "    return x", "function g() {", "}", "class A {", "  if (x) {", "fn main() {", "SELECT * FROM t;",
        "# Heading", "## Sub", "```", "\\section{Intro}", "<h1>Title</h1>", "<p>Text</p>", "key: value", "[table]",
        "-- comment", "// comment", "/** doc */", "@decorator", "", "", "plain words here and there", "x" * 50,
    ]  # fmt: skip

    for _ in range(30):
        text = "\n".join(rng.choice(lines) for _ in range(rng.randint(0, 60)))
        size = rng.randint(5, 200)
        overlap = rng.randint(0, size - 1)
        _keeps_promises(text, split.code(language, size, overlap)(text), size)


def test_languages_accept_aliases_and_refuse_unknown_ones() -> None:
    assert split.code("py").name.startswith("code(python")
    assert split.code(".ts").name.startswith("code(typescript")
    assert split.code("C++").name.startswith("code(cpp")

    with pytest.raises(ValueError, match="No splitter for 'cobol'"):
        split.code("cobol")


# ------------------------------------------------------------------ Markdown
MARKDOWN = """---
title: Shop guide
---
# Install

Run this:

```bash
# not a heading
pip install orqestra
```

Setext title
============

Body text.

Sub part
--------

More text.
"""


def test_by_heading_ignores_hashes_in_code_and_reads_underlined_headings() -> None:
    pieces = split.by_heading(500)(MARKDOWN)

    assert [p.heading for p in pieces] == [None, "Install", "Setext title", "Setext title > Sub part"]
    assert "# not a heading" in pieces[1].text  # the shell comment stayed in its section
    assert pieces[0].text.startswith("---\ntitle")


def test_a_paragraph_line_followed_by_dashes_is_not_a_heading() -> None:
    text = "First line of a paragraph\nsecond line\n---\nafter"

    assert [p.heading for p in split.by_heading(500)(text)] == [None]


def test_markdown_does_not_cut_inside_a_code_block_that_fits() -> None:
    block = "```python\nx = 1\n\ny = 2\n\nz = 3\n```"
    text = f"# A\n\nIntro paragraph.\n\n{block}\n\nOutro paragraph."
    pieces = split.markdown(60, 0)(text)

    assert any(block in p.text for p in pieces)
    _keeps_promises(text, pieces, 60)


def test_a_code_block_longer_than_the_size_is_still_cut() -> None:
    text = "```\n" + "\n".join(f"line {i}" for i in range(50)) + "\n```"
    pieces = split.markdown(40, 0)(text)

    assert len(pieces) > 1
    _keeps_promises(text, pieces, 40)


@pytest.mark.parametrize("seed", range(200))
def test_markdown_splitters_keep_their_promises_on_random_text(seed: int) -> None:
    rng = random.Random(seed)
    parts = ["# Title", "## Sub", "text words here.", "```", "~~~", "---", "===", "- item", "> quote", "", "", "x" * rng.randint(1, 30)]
    text = "\n".join(rng.choice(parts) for _ in range(rng.randint(0, 80)))
    size = rng.randint(1, 150)
    overlap = rng.randint(0, size - 1)
    splitter = rng.choice([split.markdown(size, overlap), split.by_heading(size, overlap)])

    _keeps_promises(text, splitter(text), size)


# ------------------------------------------------------------------ keep and tokens
def test_a_separator_can_start_the_next_part() -> None:
    text = "intro\nclass A: pass\nclass B: pass"
    pieces = split.recursive(15, 0, separators=["\nclass ", ""], keep="start")(text)

    assert [p.text for p in pieces] == ["intro", "class A: pass", "class B: pass"]
    assert "keep=start" in split.recursive(15, 0, keep="start").name


class _WordTokenizer:
    name_or_path = "words"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return text.split()


def test_sizes_can_be_counted_by_any_tokenizer() -> None:
    count = split.tokens(_WordTokenizer())
    pieces = split.recursive(5, 0, length=count)("one two three four five six seven eight nine ten eleven")

    assert [p.text for p in pieces] == ["one two three four five", "six seven eight nine ten", "eleven"]
    assert count.__name__ == "tokens:words"
    assert "tokens:words" in split.recursive(5, 0, length=count).name


def test_a_tokenizer_without_encode_is_refused() -> None:
    with pytest.raises(TypeError, match="encode"):
        split.tokens(object())


def test_counting_by_encoding_name_says_what_to_install() -> None:
    try:
        import tiktoken  # type: ignore[import-not-found, unused-ignore]  # noqa: F401
    except ImportError:
        with pytest.raises(ProviderNotInstalledError, match="pip install tiktoken"):
            split.tokens("cl100k_base")
    else:  # pragma: no cover - only when tiktoken is installed
        assert split.tokens("cl100k_base")("hello world") == 2


# ------------------------------------------------------------------ semantic
def _topics(texts: list[str]) -> list[list[float]]:
    """A fake embedding: which topic words a window mentions."""
    return [[float("rice" in t or "naira" in t), float("goal" in t or "match" in t), 0.01] for t in texts]


FOOD_THEN_FOOTBALL = (
    "Rice costs 85000 naira. The rice market opens early. Rice traders sell in naira. "
    "The match ended late. A goal came in the last minute. The match was full."
)


async def test_semantic_cuts_where_the_topic_changes() -> None:
    splitter = split.semantic(FunctionEmbedder(_topics, name="topics"), buffer=0, min_size=0, threshold="percentile", amount=50)
    result = await splitter.asplit(FOOD_THEN_FOOTBALL)

    assert [p.text.split(".")[0] for p in result.pieces] == ["Rice costs 85000 naira", "The match ended late"]
    _keeps_promises(FOOD_THEN_FOOTBALL, result.pieces, 2000)
    assert isinstance(splitter, split.AsyncSplitter) and isinstance(splitter, split.Splitter)
    assert splitter(FOOD_THEN_FOOTBALL) == result.pieces  # the sync call gives the same


@pytest.mark.parametrize("threshold", ["percentile", "std", "iqr", "gradient"])
async def test_every_semantic_threshold_keeps_the_promises(threshold: split.ThresholdKind) -> None:
    splitter = split.semantic(FunctionEmbedder(_topics, name="topics"), threshold=threshold, max_size=60, min_size=10)
    text = FOOD_THEN_FOOTBALL * 3

    _keeps_promises(text, (await splitter.asplit(text)).pieces, 60)


async def test_semantic_falls_back_on_short_texts_and_checks_its_settings() -> None:
    splitter = split.semantic(FunctionEmbedder(_topics, name="topics"))

    assert [p.text for p in (await splitter.asplit("One sentence only.")).pieces] == ["One sentence only."]
    assert (await splitter.asplit("   ")).pieces == []

    with pytest.raises(ValueError, match="threshold"):
        split.semantic(FunctionEmbedder(_topics, name="t"), threshold="median")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="min_size"):
        split.semantic(FunctionEmbedder(_topics, name="t"), min_size=500, max_size=100)


async def test_a_knowledge_base_awaits_a_semantic_splitter(tmp_path: Path) -> None:
    calls: list[int] = []

    def counting(texts: list[str]) -> list[list[float]]:
        calls.append(len(texts))
        return _topics(texts)

    kb = KnowledgeBase(
        "semantic-kb",
        embedder=FunctionEmbedder(_topics, name="topics"),
        store=MemoryStore(),
        split=split.semantic(FunctionEmbedder(counting, name="counting"), buffer=0, min_size=0, amount=50),
    )
    result = await kb.aadd_text(FOOD_THEN_FOOTBALL, source="mixed.txt")

    assert result.chunks == 2 and calls == [6]  # one embedding per sentence, once
    again = await kb.aadd_text(FOOD_THEN_FOOTBALL, source="mixed.txt")
    assert again.unchanged == 1 and calls == [6]  # unchanged: not split (or paid for) again
    hits = await kb.asearch("goal", mode="keyword")
    assert hits[0].text.startswith("The match ended late")
