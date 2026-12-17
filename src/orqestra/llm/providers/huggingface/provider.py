# src/orqestra/llm/providers/huggingface/provider.py
"""Hugging Face Inference Providers: Hugging Face's own OpenAI-compatible API (not yet exercised against the live API).

``https://router.huggingface.co/v1`` is Hugging Face's address, not a third party's. It forwards each request to
one of the backends that serve the model (Together, Groq, Novita, Fireworks, Hugging Face's own ``hf-inference`` ...)
and bills it through your Hugging Face account at the backend's own rate.

Model names are Hub ids, optionally followed by a policy: ``huggingface:openai/gpt-oss-120b`` (fastest, the default),
``:cheapest``, ``:preferred`` (your order in Hugging Face's settings) or ``:<provider>`` such as ``:groq``.

The catalog here is empty on purpose (many backends, many prices). Load the live list instead::

    provider = HuggingFaceProvider()
    await provider.refresh_prices()          # one GET /models: prices, context length, tool support per backend
    llm = LLM("huggingface:openai/gpt-oss-120b:cheapest", providers={"huggingface": provider})

A response then carries a cost for that policy's backend. When the policy cannot be decided from the list
(``:preferred``), the highest live price is used, so a computed cost is never below the bill.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from orqestra.core.types import ModelCapabilities
from orqestra.llm.capabilities import ModelInfo
from orqestra.llm.listing import ModelListing, ProviderOffer
from orqestra.llm.pricing import Price
from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider
from orqestra.llm.providers.huggingface import config

__all__ = ["HuggingFaceProvider"]


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _flag(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


class HuggingFaceProvider(OpenAIStyleProvider):
    """Hugging Face Inference Providers, OpenAI-compatible (not yet exercised against the live API)."""

    default_name = config.NAME
    default_base_url = config.BASE_URL
    catalog = config.CATALOG

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._listings: dict[str, ModelListing] = {}

    # ------------------------------------------------------------ the live list
    def parse_listing(self, item: Mapping[str, Any]) -> ModelListing:
        """A ``GET /v1/models`` entry: ``providers`` holds one record per backend (fields as documented by Hugging Face)."""
        architecture = item.get("architecture")
        architecture = architecture if isinstance(architecture, Mapping) else {}
        offers: list[ProviderOffer] = []

        for entry in item.get("providers") or []:
            if not isinstance(entry, Mapping) or not isinstance(entry.get("provider"), str):
                continue

            pricing = entry.get("pricing")
            pricing = pricing if isinstance(pricing, Mapping) else {}
            context = entry.get("context_length")

            offers.append(
                ProviderOffer(
                    provider=entry["provider"],
                    status=entry.get("status") if isinstance(entry.get("status"), str) else None,
                    context_length=int(context) if isinstance(context, (int, float)) and context > 0 else None,
                    input_price=_number(pricing.get("input")),
                    output_price=_number(pricing.get("output")),
                    supports_tools=_flag(entry.get("supports_tools")),
                    supports_structured_output=_flag(entry.get("supports_structured_output")),
                    first_token_latency_ms=_number(entry.get("first_token_latency_ms")),
                    throughput=_number(entry.get("throughput")),
                    is_free=_flag(entry.get("is_free")),
                    is_model_author=_flag(entry.get("is_model_author")),
                )
            )

        owner = item.get("owned_by")

        return ModelListing(
            id=str(item["id"]),
            owned_by=owner if isinstance(owner, str) else None,
            input_modalities=tuple(str(m) for m in architecture.get("input_modalities") or ()),
            output_modalities=tuple(str(m) for m in architecture.get("output_modalities") or ()),
            offers=tuple(offers),
            raw=dict(item),
        )

    async def refresh_prices(self) -> list[ModelListing]:
        """Fetch the live list once and keep it, so ``price()`` can answer for any model on it."""
        listings = await self.alist_models()
        self._listings = {listing.id: listing for listing in listings}

        return listings

    # --------------------------------------------------- "org/model:policy" lookups
    @staticmethod
    def split_model(model: str) -> tuple[str, str | None]:
        """``"openai/gpt-oss-120b:cheapest"`` -> ``("openai/gpt-oss-120b", "cheapest")``. Hub ids contain no colon."""
        base, _, policy = model.partition(":")

        return base, (policy or None)

    def capabilities(self, model: str) -> ModelCapabilities:
        return super().capabilities(self.split_model(model)[0])

    def model_info(self, model: str) -> ModelInfo | None:
        return super().model_info(self.split_model(model)[0])

    def catalog_reasoning_efforts(self, model: str) -> tuple[str, ...] | None:
        return super().catalog_reasoning_efforts(self.split_model(model)[0])

    def price(self, model: str) -> Price | None:
        """Your override, else the live list (after ``refresh_prices()``), else the catalog, else ``None``."""
        explicit = super().price(model)

        if explicit is not None:
            return explicit

        base, policy = self.split_model(model)
        listing = self._listings.get(base)

        if listing is not None:
            offer = listing.choose(policy)

            if offer is None or not offer.priced:
                offer = listing.highest_price()  # undecidable policy: never below the bill

            if offer is not None and offer.input_price is not None and offer.output_price is not None:
                return Price(input=offer.input_price, output=offer.output_price)

        return super().price(base) if base != model else None
