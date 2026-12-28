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
    """Split text into the words that keyword search matches.

    Words are case-folded and Unicode-normalised, so the same letter typed two ways matches. Diacritics are kept
    and there is no stemming.

    Args:
        text: Any text.

    Returns:
        The words, in order.

    Example:
        ```python
        from orqestra.knowledge.keyword import tokens

        tokens("Order ORD-1001, please!")     # ['order', 'ord', '1001', 'please']
        ```
    """
    return _WORD.findall(unicodedata.normalize("NFC", text).casefold())


def bm25(query: str, documents: Sequence[tuple[str, str]], *, k: int, k1: float = 1.5, b: float = 0.75) -> list[tuple[str, float]]:
    """Rank texts against a query with BM25.

    Args:
        query: The search words.
        documents: ``(id, text)`` pairs.
        k: The most results to return.
        k1: How quickly repeating a word stops adding to the score.
        b: How strongly longer texts are penalised, from 0 to 1.

    Returns:
        Up to ``k`` ``(id, score)`` pairs, best first. Texts with none of the query's words are left out.
    """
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
    """A fixed number for a word, used as its position in a sparse vector.

    The same word gets the same number in every process and on every machine.

    Args:
        word: The word.

    Returns:
        A whole number from 0 to 2**32 - 1.
    """
    return int.from_bytes(hashlib.blake2b(word.encode("utf-8"), digest_size=4).digest(), "big")


def sparse_document(text: str, *, k1: float = 1.2, b: float = 0.75, avg_len: float = 256.0) -> tuple[list[int], list[float]]:
    """Turn a text into a BM25 sparse vector for a database that applies inverse document frequency itself.

    Each word gets the weight ``tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg_len))``. Qdrant's IDF modifier
    and Chroma's BM25 sparse index then rank by BM25 using the statistics of the whole collection.

    Args:
        text: The text.
        k1: Term-frequency saturation.
        b: Length normalisation, from 0 to 1.
        avg_len: The expected number of words per chunk.

    Returns:
        ``(indices, values)``, both empty when the text has no words.
    """
    counts = Counter(term_id(word) for word in tokens(text))
    length = sum(counts.values())

    if not length:
        return [], []

    norm = k1 * (1 - b + b * length / avg_len)
    indices = sorted(counts)

    return indices, [counts[i] * (k1 + 1) / (counts[i] + norm) for i in indices]


def sparse_query(text: str) -> tuple[list[int], list[float]]:
    """Turn a query into a BM25 sparse vector: weight 1 for each distinct word.

    Args:
        text: The query.

    Returns:
        ``(indices, values)``.
    """
    indices = sorted({term_id(word) for word in tokens(text)})

    return indices, [1.0] * len(indices)


def reciprocal_rank_fusion(rankings: Iterable[Sequence[str]], *, weights: Sequence[float] | None = None, constant: int = 60) -> list[tuple[str, float]]:
    """Merge several ranked lists of ids into one.

    Each id scores ``weight / (constant + rank)`` in every list it appears in. Because only ranks are used, it can
    combine methods whose scores are on different scales, such as cosine similarity and BM25. Hybrid search uses
    this.

    Args:
        rankings: Lists of ids, each best first.
        weights: One weight per list. All 1 by default.
        constant: Larger values make the difference between top ranks smaller.

    Returns:
        ``(id, score)`` pairs, best first.

    Raises:
        ValueError: The number of weights does not match the number of lists.

    Example:
        ```python
        from orqestra.knowledge.keyword import reciprocal_rank_fusion

        best = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c"]])
        best[0][0]                            # 'b'
        ```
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
