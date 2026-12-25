# src/orqestra/llm/price_sources.py
"""Where a model's price comes from, and in which order the sources are asked.

For each call the first source that knows the model's price wins:

1. ``"yours"``: ``input_cost_per_mtok`` / ``output_cost_per_mtok`` in ``llm.yml`` or ``oq.Model(...)``, or ``prices=``
   on a provider. Always first: a negotiated discount is something no public list knows.
2. ``"live"``: the provider's own price list, for providers that publish one (OpenRouter, Together, Hugging Face),
   after ``llm.refresh_prices()``.
3. ``"litellm"``: LiteLLM's community price list (see ``orqestra.llm.litellm_prices``).
4. ``"catalog"``: Orqestra's own ``models.json``, checked by hand.

If none knows it, the cost is ``None``: unknown, never zero.

``set_price_sources`` changes the order of the shared lists (3 and 4) or leaves one out:

>>> oq.catalog.set_price_sources("catalog")              # Orqestra's models.json only, no LiteLLM
>>> oq.catalog.set_price_sources("catalog", "litellm")   # models.json first, LiteLLM for models it lacks

Every response says which source priced it: ``response.usage.price_source`` and ``response.usage.price_checked_on``
(the date that price was last checked or fetched; ``None`` for your own prices).
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

from orqestra.core.errors import ConfigurationError
from orqestra.llm.litellm_prices import (
    LITELLM_SOURCE_URL,
    LiteLLMPrices,
    cache_path,
    litellm_prices,
    litellm_snapshot_from_upstream,
    use_litellm_prices,
)
from orqestra.llm.pricing import Price

if TYPE_CHECKING:
    from orqestra.llm.capabilities import ModelCatalog

__all__ = [
    "PriceLookup",
    "PriceSource",
    "aupdate_prices",
    "price_sources",
    "set_price_sources",
    "shared_price",
    "update_prices",
]

#: Which source a price came from.
PriceSource = Literal["yours", "live", "litellm", "catalog"]
SharedSource = Literal["litellm", "catalog"]

_DEFAULT: tuple[SharedSource, ...] = ("litellm", "catalog")
_order: tuple[SharedSource, ...] = _DEFAULT
_order_lock = threading.Lock()


class PriceLookup(NamedTuple):
    """A price and where it came from. ``price`` is ``None`` when no source knows the model."""

    price: Price | None
    source: PriceSource | None = None
    checked_on: date | None = None


NOT_PRICED = PriceLookup(None)


def set_price_sources(*sources: SharedSource) -> None:
    """Choose which shared price lists are used, and in which order (default ``"litellm", "catalog"``).

    Your own prices and live provider lists always come first. Call with no arguments to restore the default.

    Raises:
        ConfigurationError: An unknown or repeated source.
    """
    global _order
    chosen = tuple(sources) or _DEFAULT

    if any(source not in ("litellm", "catalog") for source in chosen) or len(set(chosen)) != len(chosen):
        raise ConfigurationError(f"Price sources must be 'litellm' and/or 'catalog', each at most once; got {list(sources)}.")

    with _order_lock:
        _order = chosen


def price_sources() -> tuple[SharedSource, ...]:
    """The shared price lists in use, in order."""
    return _order


def shared_price(provider: str, model: str, catalog: ModelCatalog | None) -> PriceLookup:
    """The price from the shared lists, in the configured order: LiteLLM (for ``provider``) and ``catalog``."""
    for source in _order:
        if source == "litellm":
            prices = litellm_prices()
            found = prices.price(provider, model) if prices is not None else None

            if found is not None:
                return PriceLookup(found, "litellm", prices.fetched_on if prices is not None else None)
        elif catalog is not None:
            found = catalog.price(model)

            if found is not None:
                return PriceLookup(found, "catalog", catalog.verified_on)

    return NOT_PRICED


def yours(price: Price | None) -> PriceLookup:
    return PriceLookup(price, "yours") if price is not None else NOT_PRICED


def live(price: Price | None) -> PriceLookup:
    return PriceLookup(price, "live", datetime.now(UTC).date()) if price is not None else NOT_PRICED


# ============================================================================
# A NEWER COPY OF LITELLM'S LIST, ON REQUEST
# ============================================================================


async def aupdate_prices(*, url: str = LITELLM_SOURCE_URL, timeout: float = 60.0) -> LiteLLMPrices:
    """Download LiteLLM's current price list, keep what Orqestra uses, save it and use it from now on.

    It is saved under ``$ORQESTRA_HOME/catalogs/`` (else ``~/.orqestra/catalogs/``), so later processes use it too
    while it is newer than the snapshot that ships with Orqestra. Nothing else is sent or stored.

    Raises:
        ProviderError: The download failed (no network, an error answer); the prices in use do not change.
        ConfigurationError: The file was not LiteLLM's price list.
    """
    import httpx2

    from orqestra.core.errors import error_from_exception
    from orqestra.llm.providers._base.tls import system_trust

    try:
        async with httpx2.AsyncClient(timeout=timeout, verify=system_trust(), follow_redirects=True) as client:
            answer = await client.get(url, headers={"User-Agent": "orqestra-price-update"})
            answer.raise_for_status()
            data: Any = answer.json()
    except ValueError as exc:
        raise ConfigurationError(f"{url} did not return JSON: {exc}") from exc
    except Exception as exc:
        raise error_from_exception(exc, provider="litellm") from exc

    if not isinstance(data, Mapping):
        raise ConfigurationError(f"{url} is not LiteLLM's price list (expected a JSON object).")

    snapshot = litellm_snapshot_from_upstream(cast("Mapping[str, Any]", data))
    prices = LiteLLMPrices(snapshot, origin=url)

    if len(prices) == 0:
        raise ConfigurationError(f"{url} had no prices for Orqestra's providers; the prices in use are unchanged.")

    target = cache_path()

    if target is not None:
        import json

        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(snapshot, indent=1, sort_keys=True), encoding="utf-8")
        temporary.replace(target)  # atomic: a crash never leaves half a file
        prices.origin = str(target)

    use_litellm_prices(prices)

    return prices


def update_prices(*, url: str = LITELLM_SOURCE_URL, timeout: float = 60.0) -> LiteLLMPrices:
    """Synchronous ``aupdate_prices``. Inside a running event loop, use ``await oq.catalog.aupdate_prices()``."""
    from orqestra.llm.streaming import run_sync

    return run_sync(aupdate_prices(url=url, timeout=timeout))
