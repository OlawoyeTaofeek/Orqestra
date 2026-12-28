"""Keyword ranking (BM25) and rank fusion, in plain Python.

BM25 scores a text higher when it contains the query's words, more so for rare words and for shorter texts. It finds
exact names, codes and numbers ("ORD-1001", "Section 12(b)") that embeddings often miss, which is why hybrid search
(dense and keyword, fused) usually beats either one alone.

Words are lowercase Unicode word characters, so Yoruba, Hausa, Igbo, Swahili and other languages with diacritics are
matched as written ("ọjà" matches "ọjà", not "oja"). There is no stemming: "refunds" does not match "refund".
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence

__all__ = ["bm25", "reciprocal_rank_fusion", "sparse_document", "sparse_query", "term_id", "tokens"]

_WORD = re.compile(r"\w+", re.UNICODE)


def tokens(text: str) -> list[str]:
    """Lowercase words, with Unicode normalised so the same letter typed two ways matches."""
    return _WORD.findall(unicodedata.normalize("NFC", text).casefold())


def bm25(query: str, documents: Sequence[tuple[str, str]], *, k: int, k1: float = 1.5, b: float = 0.75) -> list[tuple[str, float]]:
    """The ``k`` best ``(id, score)`` pairs of ``documents`` (``(id, text)``) for ``query``. Texts with none of the
    query's words are left out."""
    wanted = set(tokens(query))

    if not wanted or not documents:
        return []

    counted = [(doc_id, Counter(tokens(text))) for doc_id, text in documents]
    average = sum(sum(c.values()) for _, c in counted) / len(counted) or 1.0
    frequency = Counter(word for _, c in counted for word in wanted if word in c)
    total = len(counted)
    results: list[tuple[str, float]] = []

    for doc_id, counts in counted:
        length = sum(counts.values())
        value = 0.0

        for word in wanted:
            tf = counts.get(word, 0)

            if not tf:
                continue

            idf = math.log(1 + (total - frequency[word] + 0.5) / (frequency[word] + 0.5))
            value += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average))

        if value > 0:
            results.append((doc_id, value))

    results.sort(key=lambda item: (-item[1], item[0]))

    return results[:k]


def term_id(word: str) -> int:
    """A fixed whole number (0 to 2**32 - 1) for ``word``: the index of its weight in a sparse vector. The same word
    always gets the same number, in every process and on every machine."""
    return int.from_bytes(hashlib.blake2b(word.encode("utf-8"), digest_size=4).digest(), "big")


def sparse_document(text: str, *, k1: float = 1.2, b: float = 0.75, avg_len: float = 256.0) -> tuple[list[int], list[float]]:
    """``text`` as a BM25 sparse vector: for each word, its term-frequency weight
    ``tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg_len))``.

    A database that multiplies by the inverse document frequency itself (Qdrant's ``Modifier.IDF``, Chroma's
    ``bm25=True`` sparse index) then ranks exactly by BM25, with the frequencies of the whole collection, kept up to
    date by the database. ``avg_len`` is the expected number of words per chunk.
    """
    counts = Counter(term_id(word) for word in tokens(text))
    length = sum(counts.values())

    if not length:
        return [], []

    norm = k1 * (1 - b + b * length / avg_len)
    indices = sorted(counts)

    return indices, [counts[i] * (k1 + 1) / (counts[i] + norm) for i in indices]


def sparse_query(text: str) -> tuple[list[int], list[float]]:
    """``text`` as a BM25 query vector: weight 1 for each distinct word (the database adds the IDF)."""
    indices = sorted({term_id(word) for word in tokens(text)})

    return indices, [1.0] * len(indices)


def reciprocal_rank_fusion(rankings: Iterable[Sequence[str]], *, weights: Sequence[float] | None = None, constant: int = 60) -> list[tuple[str, float]]:
    """Merge ranked id lists: each id scores ``weight / (constant + rank)`` in every list it is in. Best first.

    Rank fusion needs no score calibration between methods (cosine and BM25 are on different scales), which is why
    it is the standard way to combine them.
    """
    lists = list(rankings)
    weights = list(weights) if weights is not None else [1.0] * len(lists)

    if len(weights) != len(lists):
        raise ValueError("Give one weight per ranking.")

    fused: dict[str, float] = {}

    for ranking, weight in zip(lists, weights, strict=True):
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + weight / (constant + rank)

    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))
