# src/orqestra/llm/pricing.py
"""What a call costs.

``Price`` holds a model's rates in USD per million tokens and turns a ``Usage`` into dollars:

>>> price = Price(input=2.0, output=10.0, cached_input=0.10)
>>> price.cost(Usage(input_tokens=10_000, output_tokens=500, cached_input_tokens=8_000))
0.0098

Where prices come from, in order of priority:

1. What the provider reported on the response (``usage.cost_usd`` already set): never overwritten.
2. ``input_cost_per_mtok`` / ``output_cost_per_mtok`` on a model in ``llm.yml`` (``price_from_entry``).
3. The provider's ``models.json`` (``price_for``).

If none of those has a price, the cost is ``None``: unknown, not zero. A budget counts such calls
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
from typing import TYPE_CHECKING, Literal, NamedTuple

from pydantic import Field, model_validator

from orqestra.core.errors import ConfigurationError, PricingUnavailableError
from orqestra.core.models import OrqestraModel
from orqestra.core.usage import Usage

if TYPE_CHECKING:
    from orqestra.core.settings import ModelEntry

__all__ = [
    "Price",
    "PriceTier",
    "PriceUnit",
    "UnitPrice",
    "HOSTED_TOOL_PRICES",
    "apply_cost",
    "price_for",
    "price_from_entry",
    "require_price",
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


class _Rates(NamedTuple):
    input: Decimal
    output: Decimal
    cached_input: Decimal
    cache_write: Decimal


class PriceTier(OrqestraModel):
    """Rates that replace the base rates when the prompt is longer than ``above_input_tokens``.

    The whole request is billed at these rates, not only the tokens past the threshold.
    """

    above_input_tokens: int = Field(gt=0)
    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cached_input: float | None = Field(default=None, ge=0)
    cache_write: float | None = Field(default=None, ge=0)


class Price(OrqestraModel):
    """A model's rates in USD per million tokens.

    Args:
        input: Rate for input tokens that were not cached.
        output: Rate for output tokens (reasoning included).
        cached_input: Rate for input read from the prompt cache (default: ``input``).
        cache_write: Rate for input written to the prompt cache (default: ``input``).
        tiers: Long-prompt rates, see the module notes. Thresholds must increase.
        valid_up_to_input_tokens: Prompt size beyond which these rates are not known.
    """

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cached_input: float | None = Field(default=None, ge=0)
    cache_write: float | None = Field(default=None, ge=0)
    tiers: tuple[PriceTier, ...] = ()
    valid_up_to_input_tokens: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _check_tiers(self) -> Price:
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
        """Dollars for ``usage``, or ``None`` when it cannot be priced (no usage reported, or beyond the known rates)."""
        if usage.is_empty:
            return None

        return self.estimate(
            usage.input_tokens,
            usage.output_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cache_write_tokens=usage.cache_write_tokens,
        )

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

    Chat models use ``Price`` (per million tokens). This is only a record of what the provider
    lists; Orqestra does not compute costs from it yet.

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
    """The catalog price of ``provider``'s ``model``, or ``None`` when it is not priced.

    >>> price_for("groq", "openai/gpt-oss-120b")
    """
    from orqestra.llm.capabilities import get_catalog

    catalog = get_catalog(provider)

    return catalog.price(model) if catalog is not None else None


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


def apply_cost(usage: Usage, price: Price | None, *, overwrite: bool = False) -> Usage:
    """``usage`` with ``cost_usd`` filled in from ``price``.

    A cost the provider already reported is kept unless ``overwrite`` is true. Without a price,
    or when the usage cannot be priced, the usage comes back unchanged (cost stays ``None``).
    """
    if price is None or (usage.cost_usd is not None and not overwrite):
        return usage

    cost = price.cost(usage)

    if cost is None:
        return usage

    hosted = usage.provider_data.get("hosted_tool_cost_usd")

    return usage.with_cost(cost + float(hosted) if isinstance(hosted, (int, float)) else cost)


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

    return usage.evolve(provider_data=data)

