"""Filters (one meaning on every store) and splitters (positions that always point back into the text)."""

from __future__ import annotations

from itertools import pairwise

import pytest

from orqestra.errors import UnsupportedFilterError
from orqestra.knowledge import F, split
from orqestra.knowledge.filters import And, Compare, Not, Or, all_of, matches, operators_in, to_filter

# ------------------------------------------------------------------ filters


def test_python_operators_build_filters() -> None:
    node = (F("year") >= 2020) & F("lang").is_in(["yo", "en"]) | ~(F("draft") == True)

    assert isinstance(node, Or)
    assert isinstance(node.items[0], And)
    assert node.items[0].items == (Compare("year", "gte", 2020), Compare("lang", "in", ("yo", "en")))
    assert node.items[1] == Not(Compare("draft", "eq", True))
    assert operators_in(node) == {"or", "and", "gte", "in", "not", "eq"}


def test_and_of_ands_is_flat() -> None:
    node = (F("a") == 1) & (F("b") == 2) & (F("c") == 3)

    assert isinstance(node, And) and len(node.items) == 3


def test_dictionaries_mean_the_same_as_operators() -> None:
    written = {"lang": "yo", "year": {"$gte": 2020, "$lt": 2025}, "$or": [{"kind": "faq"}, {"kind": {"$in": ["policy"]}}]}
    node = to_filter(written)

    assert node == And((
        Compare("lang", "eq", "yo"),
        And((Compare("year", "gte", 2020), Compare("year", "lt", 2025))),
        Or((Compare("kind", "eq", "faq"), Compare("kind", "in", ("policy",)))),
    ))
    assert to_filter({}) is None and to_filter(None) is None
    assert to_filter({"$not": {"lang": "en"}}) == Not(Compare("lang", "eq", "en"))


@pytest.mark.parametrize(
    "bad",
    [
        {"$xor": []},
        {"lang": {"$like": "y%"}},
        {"year": {"$in": "2020"}},
        {"$and": []},
        {"year": {"$gt": "2020"}},
        {"tags": ["a", "b"]},
        {"": 1},
    ],
)
def test_malformed_filters_are_refused_when_built(bad: dict[str, object]) -> None:
    with pytest.raises(UnsupportedFilterError):
        to_filter(bad)


def test_range_operators_compare_numbers_only() -> None:
    with pytest.raises(UnsupportedFilterError, match="numbers only"):
        F("year") > True  # noqa: B015

    with pytest.raises(UnsupportedFilterError):
        F("lang").is_in([])


def test_the_reference_rules() -> None:
    record = {"lang": "yo", "year": 2021, "flag": True, "n": 1, "price": 85000.0}

    assert matches(F("price") == 85000, record)  # int and float compare equal
    assert not matches(F("flag") == 1, record)  # True is not 1
    assert not matches(F("n") == True, record)
    assert matches(F("missing") != "x", record)  # a missing field is not equal to anything
    assert matches(F("missing").not_in(["x"]), record)
    assert not matches(F("missing") == "x", record)
    assert not matches(F("lang") > 0, record)  # ranges never match text
    assert matches(~(F("missing") > 1), record)  # not is exact negation
    assert matches(None, record)


def test_all_of_skips_none_and_flattens() -> None:
    assert all_of(None, None) is None
    assert all_of({"a": 1}, None) == Compare("a", "eq", 1)
    assert all_of(F("a") == 1, (F("b") == 2) & (F("c") == 3)) == And((Compare("a", "eq", 1), Compare("b", "eq", 2), Compare("c", "eq", 3)))


# ------------------------------------------------------------------ splitters
TEXT = (
    "# Refunds\n\nCustomers may return any item within 14 days of delivery. Items must be unused.\n\n"
    "## Damaged items\n\nA damaged item is replaced free of charge. Send a photo first. We reply within a day.\n\n"
    "# Delivery\n\nLagos orders arrive in two days. Other states take four to six days. Ọjà wa wà ní Lagos.\n"
)


@pytest.mark.parametrize(
    "splitter",
    [
        split.recursive(size=80, overlap=20),
        split.recursive(size=30, overlap=0),
        split.by_sentence(size=90, overlap=30),
        split.by_characters(size=50, overlap=10),
        split.by_heading(max_size=120, overlap=20),
        split.whole(),
    ],
    ids=lambda s: s.name.split("(")[0],
)
def test_every_piece_points_back_into_the_text(splitter: split.Splitter) -> None:
    pieces = splitter(TEXT)

    assert pieces
    for piece in pieces:
        assert TEXT[piece.start : piece.end] == piece.text
        assert piece.text == piece.text.strip() and piece.text

    covered = "".join(TEXT[p.start : p.end] for p in pieces)
    for word in ("Refunds", "photo", "Ọjà", "six"):
        assert word in covered  # no text is lost


@pytest.mark.parametrize("size", [40, 80, 120, 200])
def test_recursive_respects_size_and_never_cuts_inside_a_word(size: int) -> None:
    pieces = split.recursive(size=size, overlap=0)(TEXT)

    assert all(len(p.text) <= size for p in pieces)
    assert pieces[0].text.startswith("# Refunds")

    for piece in pieces:
        assert piece.start == 0 or not TEXT[piece.start - 1].isalnum()
        assert piece.end == len(TEXT) or not TEXT[piece.end].isalnum()


@pytest.mark.parametrize(("size", "overlap"), [(60, 30), (80, 40), (40, 39), (120, 60)])
def test_every_chunk_brings_new_text(size: int, overlap: int) -> None:
    pieces = split.recursive(size=size, overlap=overlap)(TEXT)

    assert all(b.end > a.end for a, b in pairwise(pieces))
    assert len({(p.start, p.end) for p in pieces}) == len(pieces)


def test_overlap_repeats_text_between_neighbours() -> None:
    pieces = split.recursive(size=60, overlap=30)(TEXT)

    assert len(pieces) > 2
    assert any(b.start < a.end for a, b in pairwise(pieces))  # neighbours share some text
    assert all(b.start > a.start for a, b in pairwise(pieces))  # but always move forward


def test_a_word_longer_than_size_is_cut_not_lost() -> None:
    pieces = split.recursive(size=10, overlap=0)("abcdefghijklmnopqrstuvwxyz")

    assert "".join(p.text for p in pieces) == "abcdefghijklmnopqrstuvwxyz"
    assert all(len(p.text) <= 10 for p in pieces)


def test_by_heading_labels_each_section_with_its_path() -> None:
    pieces = split.by_heading(max_size=500)(TEXT)

    assert [p.heading for p in pieces] == ["Refunds", "Refunds > Damaged items", "Delivery"]


def test_by_heading_splits_a_long_section_but_keeps_its_heading() -> None:
    pieces = split.by_heading(max_size=60, overlap=0)(TEXT)

    assert len(pieces) > 3
    assert {p.heading for p in pieces} == {"Refunds", "Refunds > Damaged items", "Delivery"}


def test_text_before_the_first_heading_is_kept() -> None:
    pieces = split.by_heading()("Intro line.\n\n# Title\n\nBody.")

    assert [(p.text, p.heading) for p in pieces] == [("Intro line.", None), ("# Title\n\nBody.", "Title")]


def test_size_can_be_measured_in_tokens() -> None:
    def words(text: str) -> int:
        return len(text.split())

    pieces = split.recursive(size=8, overlap=0, length=words)(TEXT)

    assert all(words(p.text) <= 8 for p in pieces)
    assert "length=words" in split.recursive(size=8, overlap=0, length=words).name


def test_empty_text_gives_no_pieces() -> None:
    for splitter in (split.recursive(), split.by_heading(), split.whole(), split.by_characters(10)):
        assert splitter("  \n\n ") == []


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_bad_sizes_are_refused(size: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="size|overlap"):
        split.recursive(size=size, overlap=overlap)


def test_the_name_changes_with_the_settings() -> None:
    assert split.recursive(100, 10).name != split.recursive(100, 20).name
    assert isinstance(split.recursive(), split.Splitter)


@pytest.mark.parametrize("seed", range(1000))
def test_splitters_keep_their_promises_on_random_text(seed: int) -> None:
    import random

    rng = random.Random(seed)
    words = ["a", "Lagos", "ọjà", "ORD-1001", "naira.", "refund!", "day?", "x" * rng.randint(1, 40), "\n", "\n\n", "# Title\n", "  "]
    text = " ".join(rng.choice(words) for _ in range(rng.randint(0, 120)))
    size = rng.randint(1, 120)
    overlap = rng.randint(0, size - 1)
    splitter = rng.choice([split.recursive(size, overlap), split.by_sentence(size, overlap), split.by_characters(size, overlap), split.by_heading(size, overlap)])
    pieces = splitter(text)

    for piece in pieces:
        assert text[piece.start : piece.end] == piece.text and piece.text.strip() == piece.text != ""
        assert len(piece.text) <= size  # every separator list ends with "" (characters), so nothing is too long

    assert all(b.end > a.end for a, b in pairwise(pieces))
    covered: set[int] = set()
    for piece in pieces:
        covered.update(range(piece.start, piece.end))
    assert all(i in covered for i, ch in enumerate(text) if not ch.isspace())  # no character is lost
