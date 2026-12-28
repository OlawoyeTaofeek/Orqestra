"""Token usage accounting for the Orqestra SDK.

Providers report usage in incompatible ways. The same request, with the same
cache hit, is described like this:

=============  =========================================================================
OpenAI         ``prompt_tokens`` *includes* cached tokens; ``completion_tokens``
               includes reasoning tokens.
Anthropic      ``input_tokens`` *excludes* cache reads and writes (reported separately);
               ``output_tokens`` includes thinking.
Gemini         ``promptTokenCount`` includes cached content; ``candidatesTokenCount``
               *excludes* thinking (``thoughtsTokenCount``).
Bedrock        ``inputTokens`` excludes cache reads and writes.
=============  =========================================================================

``Usage`` normalises all of them to one meaning so cost, budgets, routing and
dashboards can add numbers from different providers safely:

* ``input_tokens``   - **everything** sent to the model, cached or not.
* ``output_tokens``  - **everything** the model produced, reasoning included.
* ``cached_input_tokens``, ``cache_write_tokens`` - the parts of ``input_tokens``
  that were read from / written to the prompt cache.
* ``reasoning_tokens`` - the part of ``output_tokens`` spent thinking.
* ``total_tokens``   - ``input_tokens + output_tokens``.

Adapters call ``Usage.from_provider(raw, provider="anthropic")``; it never
raises on odd or missing fields (a usage block must not be able to fail a
request that otherwise succeeded).

Cost lives here as an optional ``cost_usd`` filled in by ``llm.pricing`` once the
model is known; this module does not know prices.

This module imports only ``core.models``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any, Self

from pydantic import Field, model_validator

from .models import OrqestraModel

__all__ = ["Usage"]


def _num(value: Any) -> int:
    """Non-negative int from whatever a provider sent (None, float, str...)."""
    if isinstance(value, bool) or value is None:
        return 0

    if isinstance(value, (int, float)):
        return max(int(value), 0)

    if isinstance(value, str):
        try:
            return max(int(float(value)), 0)
        except ValueError:
            return 0

    return 0


def _get(raw: Mapping[str, Any] | None, *names: str) -> int:
    """First present key among ``names`` (snake_case and camelCase variants)."""
    if not isinstance(raw, Mapping):
        return 0

    for name in names:
        if raw.get(name) is not None:
            return _num(raw[name])

    return 0


def _detail(raw: Mapping[str, Any], *names: str) -> Mapping[str, Any]:
    for name in names:
        value = raw.get(name)

        if isinstance(value, Mapping):
            return value

    return {}


class Usage(OrqestraModel):
    """The tokens one call used and what they cost, the same for every provider.

    Every ``ChatResponse`` has one (``answer.usage``), and so do agent and tool-loop results, where it is the
    sum of every call. Each provider reports usage differently; Orqestra turns it into these fields and works
    out the cost from them.

    **A cost is never a guess.** ``cost_usd`` is exact, or an upper bound that ``price_note`` says is one, or
    ``None`` when a rate is unknown, with ``price_note`` saying why. It is never a made-up ``0``.

    Add usages with ``+`` or ``Usage.sum(...)``. When one part's cost is unknown, the sum keeps the known part,
    so a total never silently becomes ``None`` because one model is unpriced; ``price_note`` keeps the notes
    of every part.

    Attributes:
        input_tokens: Tokens in the prompt, cached ones included.
        output_tokens: Tokens in the answer, reasoning included.
        total_tokens: ``input_tokens + output_tokens``.
        cached_input_tokens: Input tokens read from the provider's prompt cache (billed at a lower rate).
        cache_write_tokens: Input tokens written to the prompt cache.
        reasoning_tokens: Output tokens spent on reasoning.
        input_audio_tokens: Input tokens that were audio.
        output_audio_tokens: Output tokens that were audio.
        cost_usd: The cost in dollars, or ``None`` when it is unknown.
        price_source: Where the price came from (see below).
        price_checked_on: The date that price was checked.
        price_note: Why the cost is unknown or only an upper bound.
        provider_data: The provider's own usage fields, as it sent them.

    Example:
        ```python
        import orqestra as oq

        answer = oq.LLM("openai:gpt-4o-mini").chat("Hello!")
        usage = answer.usage

        print(usage.input_tokens, usage.output_tokens, usage.cost_usd)
        print(usage.price_source, usage.price_checked_on)   # for example: litellm 2026-11-20
        ```
    """

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    input_audio_tokens: int = Field(default=0, ge=0)
    output_audio_tokens: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    #: Where the price behind ``cost_usd`` came from: ``"yours"``, ``"live"`` (the provider's price list),
    #: ``"litellm"``, ``"catalog"`` (Orqestra's models.json), ``"provider"`` (reported on the response), or
    #: ``"mixed"`` for a sum of usages priced from different sources. ``None`` when there is no cost.
    price_source: str | None = None
    #: When that price was last checked or fetched (the oldest one, for a sum). ``None`` for your own prices.
    price_checked_on: date | None = None
    #: Why ``cost_usd`` is ``None`` (a service tier, audio or cache writes with no known rate ...) or only an upper
    #: bound. ``None`` when the cost is exact or there is nothing to say.
    price_note: str | None = None
    provider_data: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _fill_total(cls, values: Any) -> Any:
        if isinstance(values, Mapping) and not values.get("total_tokens"):
            values = dict(values)
            values["total_tokens"] = _num(values.get("input_tokens")) + _num(values.get("output_tokens"))

        return values

    # ------------------------------------------------------------------ views
    @property
    def uncached_input_tokens(self) -> int:
        """Input tokens that were neither read from nor written to the cache."""
        return max(self.input_tokens - self.cached_input_tokens - self.cache_write_tokens, 0)

    @property
    def text_output_tokens(self) -> int:
        """Output tokens excluding reasoning."""
        return max(self.output_tokens - self.reasoning_tokens, 0)

    @property
    def is_empty(self) -> bool:
        return not (self.input_tokens or self.output_tokens)

    @property
    def cache_hit_ratio(self) -> float:
        """Fraction of input tokens served from the cache (0.0 when no input)."""
        return self.cached_input_tokens / self.input_tokens if self.input_tokens else 0.0

    # ------------------------------------------------------------ arithmetic
    @classmethod
    def empty(cls) -> Self:
        return cls()

    def __add__(self, other: object) -> Self:
        if not isinstance(other, Usage):
            return NotImplemented

        if self.cost_usd is None and other.cost_usd is None:
            cost = None
        else:
            cost = (self.cost_usd or 0.0) + (other.cost_usd or 0.0)

        sources = {u.price_source for u in (self, other) if u.price_source is not None}
        checked = [u.price_checked_on for u in (self, other) if u.price_checked_on is not None]
        notes = list(dict.fromkeys(part for u in (self, other) if u.price_note for part in u.price_note.split("; ")))

        return type(self)(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            input_audio_tokens=self.input_audio_tokens + other.input_audio_tokens,
            output_audio_tokens=self.output_audio_tokens + other.output_audio_tokens,
            cost_usd=cost,
            price_source=None if not sources else (sources.pop() if len(sources) == 1 else "mixed"),
            price_checked_on=min(checked) if checked else None,
            price_note=None if not notes else (notes[0] if len(notes) == 1 else "; ".join(notes)),
        )

    def __radd__(self, other: object) -> Self:
        # lets the built-in sum() start from 0
        if other == 0:
            return self

        return NotImplemented

    @classmethod
    def sum(cls, usages: Iterable[Usage]) -> Self:
        """Add many usages (an empty iterable gives an empty ``Usage``)."""
        total = cls()

        for usage in usages:
            total = total + usage

        return total

    def with_cost(self, cost_usd: float | None) -> Self:
        """Copy with ``cost_usd`` set."""
        return self.evolve(cost_usd=cost_usd)

    # --------------------------------------------------------------- parsing
    @classmethod
    def coerce(cls, value: Usage | Mapping[str, Any] | None, *, provider: str | None = None) -> Self:
        """``None`` -> empty, ``Usage`` -> itself, mapping -> ``from_provider``."""
        if value is None:
            return cls()

        if isinstance(value, Usage):
            return value  # type: ignore[return-value]

        # A dict that already uses Usage's own field names (e.g. loaded from our
        # JSON) is validated as-is; re-parsing it as a provider payload would
        # lose its detail. Provider payloads have extra keys, or the same
        # input/output keys with identical meaning, so this is unambiguous.
        if isinstance(value, Mapping) and value and set(value) <= set(cls.model_fields):
            return cls(**dict(value))

        return cls.from_provider(value, provider=provider)

    @classmethod
    def from_provider(cls, raw: Mapping[str, Any] | None, *, provider: str | None = None) -> Self:
        """Normalise a provider's usage block. Never raises.

        Args:
            raw: The provider's usage object as a dict.
            provider: ``"openai"``, ``"anthropic"``, ``"gemini"``, ``"bedrock"``,
                ``"cohere"`` or ``"ollama"``. OpenAI-compatible providers (Groq,
                DeepSeek, Together, vLLM ...) use ``"openai"`` or ``None``. When
                omitted, the format is detected from the field names.
        """
        if not isinstance(raw, Mapping) or not raw:
            return cls()

        kind = (provider or "").lower() or _detect(raw)
        builder = _BUILDERS.get(kind, _from_openai)
        fields = builder(raw)

        return cls(**fields, provider_data=dict(raw))


# ----------------------------------------------------------------------
# Per-provider normalisers: each returns Usage keyword arguments
# ----------------------------------------------------------------------


def _detect(raw: Mapping[str, Any]) -> str:
    keys = set(raw)

    if keys & {"promptTokenCount", "prompt_token_count", "candidatesTokenCount", "candidates_token_count"}:
        return "gemini"

    if keys & {"inputTokens", "outputTokens"}:
        return "bedrock"

    if "billed_units" in keys:
        return "cohere"

    if keys & {"prompt_eval_count", "eval_count"}:
        return "ollama"

    if keys & {"cache_read_input_tokens", "cache_creation_input_tokens", "cache_creation"}:
        return "anthropic"

    return "openai"


def _from_openai(raw: Mapping[str, Any]) -> dict[str, Any]:
    # Chat Completions: prompt/completion. Responses API: input/output (+ *_details).
    input_tokens = _get(raw, "prompt_tokens", "input_tokens")
    output_tokens = _get(raw, "completion_tokens", "output_tokens")
    in_detail = _detail(raw, "prompt_tokens_details", "input_tokens_details")
    out_detail = _detail(raw, "completion_tokens_details", "output_tokens_details")

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": _get(raw, "total_tokens"),
        "cached_input_tokens": _get(in_detail, "cached_tokens") or _get(raw, "prompt_cache_hit_tokens"),  # DeepSeek
        "input_audio_tokens": _get(in_detail, "audio_tokens"),
        "reasoning_tokens": _get(out_detail, "reasoning_tokens"),
        "output_audio_tokens": _get(out_detail, "audio_tokens"),
    }


def _from_anthropic(raw: Mapping[str, Any]) -> dict[str, Any]:
    cache_read = _get(raw, "cache_read_input_tokens")
    cache_write = _get(raw, "cache_creation_input_tokens")

    if not cache_write:  # newer responses break writes down by TTL
        breakdown = raw.get("cache_creation")

        if isinstance(breakdown, Mapping):
            cache_write = sum(_num(v) for v in breakdown.values())

    # Anthropic's input_tokens excludes cache reads/writes; ours includes them.
    input_tokens = _get(raw, "input_tokens") + cache_read + cache_write

    return {
        "input_tokens": input_tokens,
        "output_tokens": _get(raw, "output_tokens"),
        "cached_input_tokens": cache_read,
        "cache_write_tokens": cache_write,
        "reasoning_tokens": _get(_detail(raw, "output_tokens_details"), "thinking_tokens"),
    }


def _from_gemini(raw: Mapping[str, Any]) -> dict[str, Any]:
    thoughts = _get(raw, "thoughtsTokenCount", "thoughts_token_count")
    # candidatesTokenCount excludes thinking; ours includes it. Tool-use prompt
    # tokens are billed as input.
    input_tokens = _get(raw, "promptTokenCount", "prompt_token_count") + _get(
        raw, "toolUsePromptTokenCount", "tool_use_prompt_token_count"
    )
    output_tokens = _get(raw, "candidatesTokenCount", "candidates_token_count") + thoughts

    # Audio is billed at its own rate: the per-modality details say how much of each count was audio. Cached audio
    # is part of the cached count, so it is taken out of the audio input here.
    prompt_audio = _modality(raw, "AUDIO", "promptTokensDetails", "prompt_tokens_details")
    cached_audio = _modality(raw, "AUDIO", "cacheTokensDetails", "cache_tokens_details")

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_input_tokens": _get(raw, "cachedContentTokenCount", "cached_content_token_count"),
        "reasoning_tokens": thoughts,
        "input_audio_tokens": max(prompt_audio - cached_audio, 0),
        "output_audio_tokens": _modality(raw, "AUDIO", "candidatesTokensDetails", "candidates_tokens_details"),
    }


def _modality(raw: Mapping[str, Any], modality: str, *keys: str) -> int:
    """Tokens of one ``modality`` in Gemini's per-modality lists (``[{"modality": "AUDIO", "tokenCount": 12}]``)."""
    for key in keys:
        details = raw.get(key)

        if isinstance(details, list):
            return sum(
                _num(item.get("tokenCount", item.get("token_count")))
                for item in details
                if isinstance(item, Mapping) and str(item.get("modality", "")).upper() == modality
            )

    return 0


def _from_bedrock(raw: Mapping[str, Any]) -> dict[str, Any]:
    cache_read = _get(raw, "cacheReadInputTokens")
    cache_write = _get(raw, "cacheWriteInputTokens")

    return {
        "input_tokens": _get(raw, "inputTokens") + cache_read + cache_write,
        "output_tokens": _get(raw, "outputTokens"),
        "cached_input_tokens": cache_read,
        "cache_write_tokens": cache_write,
    }


def _from_cohere(raw: Mapping[str, Any]) -> dict[str, Any]:
    units = _detail(raw, "billed_units", "tokens")

    return {
        "input_tokens": _get(units, "input_tokens"),
        "output_tokens": _get(units, "output_tokens"),
    }


def _from_ollama(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "input_tokens": _get(raw, "prompt_eval_count"),
        "output_tokens": _get(raw, "eval_count"),
    }


_BUILDERS = {
    "openai": _from_openai,
    "azure_openai": _from_openai,
    "anthropic": _from_anthropic,
    "gemini": _from_gemini,
    "google": _from_gemini,
    "vertex": _from_gemini,
    "bedrock": _from_bedrock,
    "cohere": _from_cohere,
    "ollama": _from_ollama,
}
