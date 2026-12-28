"""Embedders: text to vectors, for a knowledge base.

    "openai:text-embedding-3-small"                        # a model name: any provider that serves embeddings
    ModelEmbedder("ollama:nomic-embed-text", query_prefix="search_query: ", document_prefix="search_document: ")
    FunctionEmbedder(model.encode, name="local:bge-small")  # your own function (sentence-transformers ...)
    HashingEmbedder()                                       # offline and free: word overlap only, for tests and demos

Every embedder says which model it is (``name``). A knowledge base records the name and vector size when it creates
a collection, and refuses to mix vectors from another model (``EmbeddingMismatchError``).

``ModelEmbedder`` sends texts in batches, keeps recent vectors in memory so the same text is not paid for twice,
charges each call to the run's budget, and stops before a call when the run is cancelled or out of budget.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from orqestra.core.context import current_run_context
from orqestra.core.usage import Usage
from orqestra.llm.media import Embedder as _ProviderEmbedder

__all__ = [
    "Embedded",
    "Embedder",
    "EmbedderLike",
    "FunctionEmbedder",
    "HashingEmbedder",
    "ModelEmbedder",
    "as_embedder",
]

Purpose = Literal["document", "query"]


@dataclass(frozen=True, slots=True)
class Embedded:
    """The result of one embedding call.

    Attributes:
        vectors: One vector per input text, in input order.
        usage: What the call used, or None when nothing was billed.
    """

    vectors: list[list[float]]
    usage: Usage | None = None


@runtime_checkable
class Embedder(Protocol):
    """The interface for turning texts into vectors.

    Any object with a ``name`` and this ``embed`` method works; you do not need to subclass it. ``purpose`` lets
    a model treat questions and documents differently. For a plain function, ``FunctionEmbedder`` is simpler.
    """

    @property
    def name(self) -> str:
        """The model's identity, recorded with each collection (include anything that changes the vectors)."""
        ...

    async def embed(self, texts: Sequence[str], *, purpose: Purpose = "document") -> Embedded:
        """Embed a batch of texts.

        Args:
            texts: The texts.
            purpose: ``"document"`` when indexing, ``"query"`` when searching.

        Returns:
            An ``Embedded`` with one vector per text, in order.
        """
        ...


EmbedderLike = Embedder | str


class ModelEmbedder:
    """Embeddings from a provider's model, chosen by name.

    This is what you get when you pass a string as a knowledge base's ``embedder``; create it yourself to set
    prefixes, dimensions or batch size. Texts are sent in batches, recent vectors are cached in memory so the
    same text is not paid for twice, each call is charged to the run's budget, and no call is started once the
    run is cancelled or out of budget.

    Args:
        model: ``"provider:model"``. OpenAI, Mistral, Together, Fireworks, Qwen, Ollama and Hugging Face serve
            embeddings.
        dimensions: Ask for shorter vectors, where the model supports it (OpenAI's ``text-embedding-3`` models).
        batch_size: Texts per request.
        query_prefix: Put before each question. Some models expect ``"search_query: "`` or ``"query: "``.
        document_prefix: Put before each document chunk.
        cache_size: Vectors kept in memory. 0 turns the cache off.
        **options: Passed on every request, such as ``timeout=`` or ``provider_options=``.

    Raises:
        ValueError: ``batch_size`` is less than 1.

    Example:
        ```python
        from orqestra.knowledge import KnowledgeBase, ModelEmbedder

        local = ModelEmbedder(
            "ollama:nomic-embed-text", query_prefix="search_query: ", document_prefix="search_document: "
        )
        kb = KnowledgeBase("notes", embedder=local, store="memory")
        ```
    """

    def __init__(
        self,
        model: str,
        *,
        dimensions: int | None = None,
        batch_size: int = 64,
        query_prefix: str = "",
        document_prefix: str = "",
        cache_size: int = 10_000,
        **options: Any,
    ) -> None:
        """Create the embedder. See the class documentation for the arguments."""
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.cache_size = cache_size
        settings: dict[str, Any] = {**({"dimensions": dimensions} if dimensions else {}), **options}
        self._client = _ProviderEmbedder(model, **settings)
        self._cache: OrderedDict[str, list[float]] = OrderedDict()

    @property
    def name(self) -> str:
        """The model's identity, including dimensions and prefixes, since they change the vectors."""
        parts = [self.model]

        if self.dimensions:
            parts.append(f"dimensions={self.dimensions}")

        if self.query_prefix or self.document_prefix:
            parts.append(f"prefixes={self.query_prefix!r}/{self.document_prefix!r}")

        return " ".join(parts)

    def _key(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    async def embed(self, texts: Sequence[str], *, purpose: Purpose = "document") -> Embedded:
        """Embed texts, using the cache first and requesting only what is missing.

        Args:
            texts: The texts.
            purpose: ``"document"`` or ``"query"``; decides which prefix is added.

        Returns:
            An ``Embedded``. Its ``usage`` is None when every vector came from the cache.

        Raises:
            BudgetExceededError: The run's budget is spent.
            ProviderError: The provider rejected or failed the request.
        """
        prefix = self.query_prefix if purpose == "query" else self.document_prefix
        prepared = [prefix + text for text in texts]
        vectors: list[list[float] | None] = [None] * len(prepared)
        missing: dict[str, list[int]] = {}

        for index, text in enumerate(prepared):
            cached = self._cache.get(self._key(text)) if self.cache_size else None

            if cached is not None:
                vectors[index] = cached
                self._cache.move_to_end(self._key(text))
            else:
                missing.setdefault(text, []).append(index)

        usage: Usage | None = None
        ctx = current_run_context()
        unique = list(missing)

        for offset in range(0, len(unique), self.batch_size):
            batch = unique[offset : offset + self.batch_size]

            if ctx is not None:
                await ctx.acheck()  # cancelled, timed out or out of budget: stop before paying for more

            response = await self._client.ainvoke(batch)

            if ctx is not None:
                await ctx.arecord_usage(response.usage)

            usage = response.usage if usage is None else usage + response.usage

            for text, vector in zip(batch, response.embeddings, strict=True):
                for index in missing[text]:
                    vectors[index] = vector

                if self.cache_size:
                    self._cache[self._key(text)] = vector

                    while len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)

        return Embedded([v for v in vectors if v is not None], usage)

    def __repr__(self) -> str:
        return f"ModelEmbedder({self.model!r})"


class FunctionEmbedder:
    """An embedder made from your own function, ``(list[str]) -> list[list[float]]``, sync or async.

    Use it for local models. A sync function runs in a worker thread so it does not block the event loop. A
    result with ``tolist()``, such as a numpy array, is accepted.

    Args:
        function: Embeds a list of texts.
        name: The model's identity, recorded with the collection to catch a change of model.
        query_function: A different call for questions, when the model needs one.

    Raises:
        ValueError: ``name`` is empty.

    Example:
        ```python
        from sentence_transformers import SentenceTransformer
        from orqestra.knowledge import FunctionEmbedder

        model = SentenceTransformer("BAAI/bge-small-en")
        embedder = FunctionEmbedder(model.encode, name="bge-small-en")
        ```
    """

    def __init__(
        self,
        function: Callable[[list[str]], Any],
        *,
        name: str,
        query_function: Callable[[list[str]], Any] | None = None,
    ) -> None:
        """Wrap ``function``. See the class documentation for the arguments."""
        if not name:
            raise ValueError("FunctionEmbedder needs a name: it is recorded with the collection to catch model changes.")

        self._function = function
        self._query_function = query_function
        self._name = name

    @property
    def name(self) -> str:
        """The name you gave this embedder."""
        return self._name

    async def embed(self, texts: Sequence[str], *, purpose: Purpose = "document") -> Embedded:
        """Embed texts with your function.

        Args:
            texts: The texts.
            purpose: ``"query"`` uses ``query_function`` when one was given.

        Returns:
            An ``Embedded`` with no usage.

        Raises:
            ValueError: The function returned a different number of vectors than texts.
        """
        function = self._query_function if purpose == "query" and self._query_function else self._function

        if asyncio.iscoroutinefunction(function):
            result = await function(list(texts))
        else:
            result = await asyncio.to_thread(function, list(texts))

        vectors = [[float(x) for x in row] for row in (result.tolist() if hasattr(result, "tolist") else result)]

        if len(vectors) != len(texts):
            raise ValueError(f"{self._name} returned {len(vectors)} vectors for {len(texts)} texts.")

        return Embedded(vectors)

    def __repr__(self) -> str:
        return f"FunctionEmbedder(name={self._name!r})"


_WORD = re.compile(r"\w+", re.UNICODE)


class HashingEmbedder:
    """Offline, free, repeatable vectors made from the words in a text (the hashing trick).

    Texts that share words get similar vectors, so search works in tests, demos and keyword-like lookups with no
    model and no network. It does not understand meaning ("car" and "vehicle" are unrelated), so use a real
    model for real applications.

    Args:
        dimensions: The vector length, at least 8.

    Raises:
        ValueError: ``dimensions`` is less than 8.

    Example:
        ```python
        from orqestra.knowledge import HashingEmbedder, KnowledgeBase

        kb = KnowledgeBase("demo", embedder=HashingEmbedder(), store="memory")
        kb.add_text("Delivery in Abuja takes three days.", source="delivery")
        kb.search("Abuja delivery")[0].source          # 'delivery'
        ```
    """

    def __init__(self, dimensions: int = 256) -> None:
        """Create the embedder. See the class documentation."""
        if dimensions < 8:
            raise ValueError("dimensions must be at least 8.")

        self.dimensions = dimensions

    @property
    def name(self) -> str:
        """``"hashing:<dimensions>"``."""
        return f"hashing:{self.dimensions}"

    def vector(self, text: str) -> list[float]:
        """The vector for one text.

        Args:
            text: The text.

        Returns:
            A unit-length vector, or all zeros when the text has no words.
        """
        vector = [0.0] * self.dimensions

        for word in _WORD.findall(text.lower()):
            digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
            slot = int.from_bytes(digest[:4], "little") % self.dimensions
            vector[slot] += 1.0 if digest[4] & 1 else -1.0

        norm = math.sqrt(sum(x * x for x in vector))

        return [x / norm for x in vector] if norm else vector

    async def embed(self, texts: Sequence[str], *, purpose: Purpose = "document") -> Embedded:
        """Embed texts. ``purpose`` makes no difference.

        Args:
            texts: The texts.
            purpose: Ignored.

        Returns:
            An ``Embedded`` with no usage.
        """
        return Embedded([self.vector(text) for text in texts])

    def __repr__(self) -> str:
        return f"HashingEmbedder(dimensions={self.dimensions})"


def as_embedder(value: EmbedderLike) -> Embedder:
    """Turn a model name or an embedder into an embedder.

    Args:
        value: ``"provider:model"``, or an ``Embedder``, returned unchanged.

    Returns:
        An ``Embedder``.

    Raises:
        TypeError: ``value`` is neither.
    """
    if isinstance(value, str):
        return ModelEmbedder(value)

    if isinstance(value, Embedder):
        return value

    raise TypeError(f"embedder must be a model name like 'openai:text-embedding-3-small' or an Embedder, not {type(value).__name__}.")
