# src/orqestra/llm/pricing.py
"""What a call costs.

``Price`` holds a model's rates in USD per million tokens and turns a ``Usage`` into dollars:

>>> price = Price(input=2.0, output=10.0, cached_input=0.10)
>>> price.cost(Usage(input_tokens=10_000, output_tokens=500, cached_input_tokens=8_000))
0.0098

Where prices come from, in order of priority:

1. What the provider reported on the response (``usage.cost_usd`` already set): never overwritten.
2. Your own price: ``input_cost_per_mtok`` / ``output_cost_per_mtok`` on a model in ``llm.yml`` (``price_from_entry``),
   or ``prices=`` on a provider.
3. The provider's live price list, for providers that publish one, after ``llm.refresh_prices()``.
4. LiteLLM's community price list, then the provider's ``models.json`` (order set by ``set_price_sources``; see
   ``orqestra.llm.price_sources`` and ``orqestra.llm.litellm_prices``).

If none of those has a price, the cost is ``None``: unknown, not zero. ``usage.price_source`` says which one priced
a response and ``usage.price_checked_on`` when that price was last checked. A budget counts such calls
but cannot put a dollar figure on them (see ``Budget``), which is better than a guess.

How the arithmetic works
------------------------
``Usage`` is already normalised (``input_tokens`` counts everything sent, cached or not;
``output_tokens`` includes reasoning), so one formula serves every provider:

    uncached input x ``input``  +  cached input x ``cached_input``
    + cache writes x ``cache_write``  +  output x ``output``

* A missing ``cached_input`` or ``cache_write`` rate falls back to ``input``: the estimate can only err high.
* Reasoning tokens are billed as output (they already are part of ``output_tokens``).
* Audio and other special token classes are billed at the text rates here. Providers that price them
  differently should report ``cost_usd`` themselves.
* **Long prompts.** Some providers charge more for the whole request once the prompt passes a size
  (OpenAI above 272k tokens, for example). ``tiers`` lists those: the tier with the largest
  ``above_input_tokens`` below the prompt size replaces the base rates for that request.
* **Known gaps.** ``valid_up_to_input_tokens`` says the table stops there (the provider charges more
  beyond it but the rate is not recorded). Past that size ``cost`` returns ``None`` rather than a low number.
* **Time-varying prices.** Where a provider has peak and off-peak rates, ``models.json`` records the
  peak rate, so the figure is never below the bill.
"""

from __future__ import annotations

from decimal import Decimal
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from pydantic import Field, model_validator

from orqestra.core.errors import ConfigurationError, PricingUnavailableError
from orqestra.core.models import OrqestraModel
from orqestra.core.usage import Usage

if TYPE_CHECKING:
    from orqestra.core.settings import ModelEntry

__all__ = [
    "CostResult",
    "Price",
    "PriceTier",
    "STANDARD_SERVICE_TIERS",
    "PriceUnit",
    "UnitPrice",
    "HOSTED_TOOL_PRICES",
    "apply_cost",
    "price_for",
    "price_from_entry",
    "require_price",
    "service_tier_name",
    "with_hosted_calls",
]

#: US dollars per call of a provider-hosted tool, added to the token cost of the response that used it.
#: Checked 2026-12-18: OpenAI web search $10 / 1k calls (https://developers.openai.com/api/docs/pricing); Anthropic
#: web search $10 / 1k searches (https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool);
#: Gemini 3 grounding $14 / 1k search queries after 5,000 free a month (https://ai.google.dev/gemini-api/docs/pricing;
#: the free allowance is not counted here, so the figure is an upper bound).
HOSTED_TOOL_PRICES: dict[tuple[str, str], float] = {
    ("openai", "web_search"): 0.010,
    ("anthropic", "web_search"): 0.010,
    ("gemini", "web_search"): 0.014,
}

_MILLION = Decimal(1_000_000)

PriceUnit = Literal["image", "megapixel", "video", "million_characters", "audio_minute", "million_tokens"]


def _dec(value: float) -> Decimal:
    # str() keeps 0.006 as 0.006; Decimal(0.006) would carry binary noise into every bill.
    return Decimal(str(value))


def _cached_audio_tokens(data: Mapping[str, Any]) -> int:
    """Cached audio tokens, where a provider reports them (Gemini's ``cacheTokensDetails``)."""
    for key in ("cacheTokensDetails", "cache_tokens_details"):
        details = data.get(key)

        if isinstance(details, list):
            return sum(
                int(item.get("tokenCount", item.get("token_count")) or 0)
                for item in details
                if isinstance(item, Mapping) and str(item.get("modality", "")).upper() == "AUDIO"
            )

    return 0


def _need(rate: Decimal | None) -> Decimal:
    assert rate is not None  # input and output always have a rate
    return rate


class _Rates(NamedTuple):
    input: Decimal
    output: Decimal
    cached_input: Decimal
    cache_write: Decimal


class PriceTier(OrqestraModel):
    """Rates that replace the base rates when the prompt is longer than ``above_input_tokens``.

    The whole request is billed at these rates, not only the tokens past the threshold. A special rate (audio,
    one-hour cache writes, reasoning) left unset here is unknown for prompts this long, not the base rate.
    """

    above_input_tokens: int = Field(gt=0)
    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cached_input: float | None = Field(default=None, ge=0)
    cached_input_explicit: float | None = Field(default=None, ge=0)
    cache_write: float | None = Field(default=None, ge=0)
    cache_write_1h: float | None = Field(default=None, ge=0)
    cache_write_extended: float | None = Field(default=None, ge=0)
    audio_input: float | None = Field(default=None, ge=0)
    cached_audio_input: float | None = Field(default=None, ge=0)
    audio_output: float | None = Field(default=None, ge=0)
    reasoning_output: float | None = Field(default=None, ge=0)


#: Service tier names that mean "the standard price" (each provider spells it differently).
STANDARD_SERVICE_TIERS = frozenset({"", "auto", "default", "standard", "standard_only", "on_demand", "on-demand"})
# LiteLLM writes "batches". No other aliases: OpenAI reports a "fast" request as "priority" while LiteLLM lists a
# separate "ultrafast" rate, so names are never merged on a guess.
_TIER_ALIASES = {"batches": "batch"}


def service_tier_name(tier: object) -> str | None:
    """The normalised name of a non-standard service tier (``"priority"``, ``"flex"``, ``"batch"`` ...), or ``None``."""
    if not isinstance(tier, str):
        return None

    name = tier.strip().lower()

    return None if name in STANDARD_SERVICE_TIERS else _TIER_ALIASES.get(name, name)


class CostResult(NamedTuple):
    """A computed cost and, when it is unknown or only an upper bound, why."""

    cost: float | None
    note: str | None = None


class Price(OrqestraModel):
    """A model's rates in USD per million tokens.

    Args:
        input: Rate for input tokens that were not cached.
        output: Rate for output tokens (reasoning included, unless ``reasoning_output`` is set).
        cached_input: Rate for input read from the prompt cache. Unset: cached tokens are charged at ``input`` and
            the cost is marked as an upper bound.
        cached_input_explicit: Rate for reads from a cache the request asked for, where it differs from the automatic
            cache (DashScope). Used only when the request carries cache hints.
        cache_write: Rate for input written to the prompt cache (five-minute cache where there are two). Unset: a
            call that writes to the cache has an unknown cost.
        cache_write_1h: Rate for writes to a one-hour cache (Anthropic). Unset: such writes make the cost unknown.
        cache_write_extended: Rate for writes to a cache kept longer still (OpenAI's extended retention).
        audio_input / cached_audio_input / audio_output: Rates for audio tokens. Unset: audio makes the cost unknown.
        reasoning_output: Rate for reasoning tokens when it differs from ``output``.
        tiers: Long-prompt rates, see the module notes. Thresholds must increase.
        valid_up_to_input_tokens: Prompt size beyond which these rates are not known.
        service_tiers: The whole price for each non-standard service tier (``"priority"``, ``"flex"``, ``"batch"``
            ...). A call served on a tier not listed here has an unknown cost.
        unpriced_units: Charges this model has that are not per token and that Orqestra cannot count: ``"image"``,
            ``"audio"``, ``"video"`` (per input item or second), ``"output_image"``, ``"character"``,
            ``"output_video"``. A call that uses one of them has an unknown cost (``"character"`` and
            ``"output_video"``, which the usage does not show: every call).
    """

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cached_input: float | None = Field(default=None, ge=0)
    cached_input_explicit: float | None = Field(default=None, ge=0)
    cache_write: float | None = Field(default=None, ge=0)
    cache_write_1h: float | None = Field(default=None, ge=0)
    cache_write_extended: float | None = Field(default=None, ge=0)
    audio_input: float | None = Field(default=None, ge=0)
    cached_audio_input: float | None = Field(default=None, ge=0)
    audio_output: float | None = Field(default=None, ge=0)
    reasoning_output: float | None = Field(default=None, ge=0)
    tiers: tuple[PriceTier, ...] = ()
    valid_up_to_input_tokens: int | None = Field(default=None, gt=0)
    service_tiers: dict[str, Price] = Field(default_factory=dict)
    unpriced_units: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check_tiers(self) -> Price:
        if any(variant.service_tiers for variant in self.service_tiers.values()):
            raise ValueError("A service tier's price cannot have service tiers of its own.")

        limits = [tier.above_input_tokens for tier in self.tiers]

        if limits != sorted(set(limits)):
            raise ValueError("Price tiers must have strictly increasing above_input_tokens.")

        if self.valid_up_to_input_tokens is not None and limits and limits[-1] >= self.valid_up_to_input_tokens:
            raise ValueError("A price tier starts above valid_up_to_input_tokens, so it could never apply.")

        return self

    # ------------------------------------------------------------------ views
    @property
    def is_free(self) -> bool:
        """True when every rate is zero (a local model)."""
        rates = [self.input, self.output, self.cached_input or 0.0, self.cache_write or 0.0]

        return all(rate == 0 for rate in rates) and all(t.input == 0 and t.output == 0 for t in self.tiers)

    def rates(self, input_tokens: int) -> _Rates | None:
        """The rates that apply to a prompt of ``input_tokens``, or ``None`` when they are not known."""
        if self.valid_up_to_input_tokens is not None and input_tokens > self.valid_up_to_input_tokens:
            return None

        base = (self.input, self.output, self.cached_input, self.cache_write)

        for tier in self.tiers:
            if input_tokens > tier.above_input_tokens:
                base = (tier.input, tier.output, tier.cached_input, tier.cache_write)

        input_rate, output_rate, cached, written = base

        return _Rates(
            _dec(input_rate),
            _dec(output_rate),
            _dec(input_rate if cached is None else cached),
            _dec(input_rate if written is None else written),
        )

    # ------------------------------------------------------------------- cost
    def cost(self, usage: Usage) -> float | None:
        """Dollars for ``usage``, or ``None`` when it cannot be priced exactly. See ``breakdown`` for the reason."""
        return self.breakdown(usage).cost

    def for_service_tier(self, tier: object) -> Price | None:
        """The price on ``tier`` (``self`` for the standard tier), or ``None`` when that tier's price is unknown."""
        name = service_tier_name(tier)

        return self if name is None else self.service_tiers.get(name)

    def breakdown(
        self,
        usage: Usage,
        *,
        service_tier: object = None,
        media: Iterable[str] = (),
        long_cache: bool = False,
        explicit_cache: bool = False,
    ) -> CostResult:
        """The cost of ``usage``: exact, an upper bound (with a note), or ``None`` (with the reason).

        Args:
            usage: What the provider reported.
            service_tier: The tier that served the call (default: ``usage.provider_data["service_tier"]``).
            media: Kinds of content the call carried that some models charge per item: ``"image"``, ``"audio"``,
                ``"video"`` (sent), ``"output_image"`` (returned).
            long_cache: The request asked for a cache lifetime longer than the default. Cache writes the usage does
                not split by lifetime are then charged at the longest known write rate, as an upper bound.
            explicit_cache: The request carries cache hints, so cache reads may be at the explicit-cache rate.

        The cost is ``None`` whenever part of the usage has no known rate: a service tier, audio tokens, cache
        writes, one-hour cache writes, a provider-hosted tool, a per-item charge, or a prompt longer than the rates
        cover. It is never a guess.
        """
        if usage.is_empty:
            return CostResult(None, "the provider reported no token usage")

        tier = usage.provider_data.get("service_tier") if service_tier is None else service_tier
        price = self.for_service_tier(tier)

        if price is None:
            return CostResult(None, f"the price of the '{service_tier_name(tier)}' service tier is not known for this model")

        if "character" in price.unpriced_units:
            return CostResult(None, "this model is billed per character, which Orqestra does not count")

        if "output_video" in price.unpriced_units:
            return CostResult(None, "this model bills generated video at its own rate, which the usage does not separate")

        per_item = sorted(set(media) & set(price.unpriced_units))

        if per_item:
            return CostResult(None, f"this model charges per {', '.join(per_item)}, which Orqestra does not count")

        hosted = usage.provider_data.get("hosted_tool_unpriced")

        if hosted:
            return CostResult(None, f"the provider-hosted tool {', '.join(sorted(hosted))} has no known price")

        return price._tokens(usage, long_cache=long_cache, explicit_cache=explicit_cache)

    def _tokens(self, usage: Usage, *, long_cache: bool = False, explicit_cache: bool = False) -> CostResult:
        rates = self._component_rates(usage.input_tokens)

        if rates is None:
            return CostResult(None, f"the price for prompts of {usage.input_tokens:,} tokens is not known")

        breakdown = usage.provider_data.get("cache_creation")
        split = isinstance(breakdown, Mapping) and "ephemeral_1h_input_tokens" in breakdown
        long_writes = min(int(breakdown.get("ephemeral_1h_input_tokens") or 0), usage.cache_write_tokens) if split else 0  # type: ignore[union-attr]
        note = None

        if long_cache and not split and usage.cache_write_tokens > 0:
            # a longer lifetime was asked for, but the usage does not say which writes got it: charge them all at the
            # longest lifetime's rate, which can only overstate the cost
            known = [rate for rate in (rates["cache_write_extended"], rates["cache_write_1h"]) if rate is not None]

            if not known:
                return CostResult(None, "the request asked for a longer cache lifetime, and its write price is not known")

            rates = {**rates, "cache_write_1h": max(known)}
            long_writes = usage.cache_write_tokens
            note = "upper bound: cache writes are charged at the longest cache lifetime's rate"
        audio_in, audio_out = usage.input_audio_tokens, usage.output_audio_tokens
        cached_audio = min(_cached_audio_tokens(usage.provider_data), usage.cached_input_tokens)
        missing = [
            what
            for what, used, rate in (
                ("cache writes", usage.cache_write_tokens - long_writes, rates["cache_write"]),
                ("one-hour cache writes", long_writes, rates["cache_write_1h"]),
                ("audio input", audio_in, rates["audio_input"]),
                ("audio output", audio_out, rates["audio_output"]),
                ("cached audio input", cached_audio, rates["cached_audio_input"]),
            )
            if used > 0 and rate is None
        ]

        if missing:
            return CostResult(None, f"this model has no known price for {' and '.join(missing)}")

        # which cache served the reads: the automatic one, or (with cache hints) possibly the explicit one
        candidates = [rates["cached_input"]]

        if explicit_cache and rates["cached_input_explicit"] is not None:
            candidates.append(rates["cached_input_explicit"])

        cached_rate: Decimal | None = None
        bound = None

        if usage.cached_input_tokens - cached_audio > 0:
            known = [rate for rate in candidates if rate is not None]

            if len(known) < len(candidates) or not known:
                cached_rate = rates["input"]
                bound = "cached input tokens are charged at the full input rate (no cache price is known)"
            elif len(set(known)) > 1:
                cached_rate = max(known)
                bound = "cached input tokens are charged at the higher of the automatic and explicit cache rates"
            else:
                cached_rate = known[0]

        if bound is not None:
            note = f"upper bound: {bound}" if note is None else f"{note}; {bound}"

        cached_text = usage.cached_input_tokens - cached_audio
        text_in = max(usage.input_tokens - usage.cached_input_tokens - usage.cache_write_tokens - audio_in, 0)
        reasoning = min(usage.reasoning_tokens, usage.output_tokens) if rates["reasoning_output"] is not None else 0
        text_out = max(usage.output_tokens - audio_out - reasoning, 0)
        total = (
            text_in * _need(rates["input"])
            + cached_text * (cached_rate or Decimal(0))
            + cached_audio * (rates["cached_audio_input"] or Decimal(0))
            + (usage.cache_write_tokens - long_writes) * (rates["cache_write"] or Decimal(0))
            + long_writes * (rates["cache_write_1h"] or Decimal(0))
            + audio_in * (rates["audio_input"] or Decimal(0))
            + text_out * _need(rates["output"])
            + reasoning * (rates["reasoning_output"] or Decimal(0))
            + audio_out * (rates["audio_output"] or Decimal(0))
        ) / _MILLION

        return CostResult(float(total), note)

    def _component_rates(self, input_tokens: int) -> dict[str, Decimal | None] | None:
        """Every rate for a prompt of ``input_tokens`` (``None`` values are unknown), or ``None`` past the known rates."""
        if self.valid_up_to_input_tokens is not None and input_tokens > self.valid_up_to_input_tokens:
            return None

        source: Price | PriceTier = self

        for tier in self.tiers:
            if input_tokens > tier.above_input_tokens:
                source = tier

        names = ("input", "output", "cached_input", "cached_input_explicit", "cache_write", "cache_write_1h", "cache_write_extended", "audio_input", "cached_audio_input", "audio_output", "reasoning_output")

        return {name: (None if getattr(source, name) is None else _dec(getattr(source, name))) for name in names}

    def estimate(
        self,
        input_tokens: int,
        output_tokens: int = 0,
        *,
        cached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> float | None:
        """Dollars for these token counts (for budgeting before a call: pass the expected ``output_tokens``).

        Returns ``None`` when the rates for a prompt this long are not known.
        """
        if min(input_tokens, output_tokens, cached_input_tokens, cache_write_tokens) < 0:
            raise ValueError("Token counts cannot be negative.")

        rates = self.rates(input_tokens)

        if rates is None:
            return None

        uncached = max(input_tokens - cached_input_tokens - cache_write_tokens, 0)
        total = (
            uncached * rates.input
            + cached_input_tokens * rates.cached_input
            + cache_write_tokens * rates.cache_write
            + output_tokens * rates.output
        ) / _MILLION

        return float(total)


class UnitPrice(OrqestraModel):
    """A price per unit for models that are not billed by the token: images, video, speech.

    Chat models use ``Price`` (per million tokens). Orqestra computes the cost of embedding calls from a
    ``million_tokens`` unit price; for the other units it is a record of what the provider lists.

    Attributes:
        amount: USD per ``unit``.
        unit: What one ``amount`` buys: an ``image``, a ``megapixel``, a ``video``, a million
            characters of speech (``million_characters``), a minute of ``audio_minute`` or
            ``million_tokens`` (embeddings).
        minimum: The amount is a starting price ("$0.039+"): size, steps or options can raise it.
        detail: The condition the amount is quoted at ("at 1K or 2K", "720p / 5s").
    """

    amount: float = Field(ge=0)
    unit: PriceUnit
    minimum: bool = False
    detail: str | None = None


# ============================================================================
# LOOKUP
# ============================================================================


def price_for(provider: str, model: str) -> Price | None:
    """The price of ``provider``'s ``model`` from the shared lists (LiteLLM, then ``models.json``, in the order
    ``set_price_sources`` sets), or ``None`` when it is not priced. The same price a call uses, unless you set your own.

    >>> price_for("groq", "openai/gpt-oss-120b")
    """
    from orqestra.llm.capabilities import get_catalog
    from orqestra.llm.price_sources import shared_price

    return shared_price(provider, model, get_catalog(provider)).price


def require_price(provider: str, model: str) -> Price:
    """Like ``price_for`` but raises when there is no price (cost-based routing needs one).

    Raises:
        PricingUnavailableError: The model has no price in the catalog.
    """
    price = price_for(provider, model)

    if price is None:
        raise PricingUnavailableError(provider=provider, model=model)

    return price


def price_from_entry(entry: ModelEntry, base: Price | None = None) -> Price | None:
    """The price a ``llm.models`` entry sets for itself, falling back to ``base``.

    ``input_cost_per_mtok`` and ``output_cost_per_mtok`` replace the catalog rates. Cache and
    long-prompt rates from the catalog are dropped when you override: they were set relative to
    the old rates and would no longer make sense. Setting only one of the two takes the other from ``base``.

    Raises:
        ConfigurationError: Only one of the two is set and there is no ``base`` to supply the other.
    """
    given_in, given_out = entry.input_cost_per_mtok, entry.output_cost_per_mtok

    if given_in is None and given_out is None:
        return base

    if given_in is None or given_out is None:
        if base is None:
            raise ConfigurationError(
                f"Model '{entry.id}' sets only one of input_cost_per_mtok / output_cost_per_mtok and has no catalog price "
                "to take the other from. Set both."
            )

        given_in = base.input if given_in is None else given_in
        given_out = base.output if given_out is None else given_out

    return Price(input=given_in, output=given_out)


def apply_cost(
    usage: Usage,
    price: Price | None,
    *,
    overwrite: bool = False,
    service_tier: object = None,
    media: Iterable[str] = (),
    long_cache: bool = False,
    explicit_cache: bool = False,
) -> Usage:
    """``usage`` with ``cost_usd`` filled in from ``price``, and ``price_note`` when it is unknown or an upper bound.

    A cost the provider already reported is kept unless ``overwrite`` is true. Without a price, or when part of the
    usage has no known rate (see ``Price.breakdown``), ``cost_usd`` stays ``None`` and ``price_note`` says why.
    """
    if usage.cost_usd is not None and not overwrite:
        return usage

    if price is None:
        return usage.evolve(price_note="no price is known for this model") if not usage.is_empty else usage

    found = price.breakdown(usage, service_tier=service_tier, media=media, long_cache=long_cache, explicit_cache=explicit_cache)

    if found.cost is None:
        return usage.evolve(cost_usd=None, price_note=found.note)

    hosted = usage.provider_data.get("hosted_tool_cost_usd")
    total = found.cost + float(hosted) if isinstance(hosted, (int, float)) else found.cost

    return usage.evolve(cost_usd=total, price_note=found.note)


def with_hosted_calls(usage: Usage, provider: str, tool: str, calls: int) -> Usage:
    """``usage`` noting ``calls`` uses of a hosted tool (``provider_data["hosted_tool_calls"]``) and, when its price is
    known, their cost (``provider_data["hosted_tool_cost_usd"]``, added to ``cost_usd`` by ``apply_cost``)."""
    if calls <= 0:
        return usage

    data = dict(usage.provider_data)
    counts = dict(data.get("hosted_tool_calls") or {})
    counts[tool] = counts.get(tool, 0) + calls
    data["hosted_tool_calls"] = counts
    price = HOSTED_TOOL_PRICES.get((provider, tool))

    if price is not None:
        data["hosted_tool_cost_usd"] = float(data.get("hosted_tool_cost_usd") or 0.0) + calls * price
    else:  # its calls cost money we cannot count: the whole cost becomes unknown rather than too low
        data["hosted_tool_unpriced"] = sorted({*data.get("hosted_tool_unpriced", ()), tool})

    return usage.evolve(provider_data=data)

