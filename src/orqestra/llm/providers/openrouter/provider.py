# src/orqestra/llm/providers/openrouter/provider.py
"""OpenRouter's OpenAI-compatible endpoint (not yet exercised against the live API).

``await provider.refresh_prices()`` reads OpenRouter's own model list (``GET /api/v1/models``), which carries each
model's price, context length, modalities and supported parameters, so prices need no hand-kept file.
OpenRouter writes prices as strings in US dollars per token (``"0.00003"``); they are converted to dollars per
million tokens. A price of ``"-1"`` means the cost varies by request, and is kept as unknown, never as a number.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from orqestra.llm.listing import ModelListing
from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider
from orqestra.llm.providers.openrouter import config

__all__ = ["OpenRouterProvider"]


def per_million(value: Any) -> float | None:
    """``"0.00003"`` (dollars per token) -> ``30.0`` (dollars per million). Unreadable or negative -> ``None``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return round(number * 1_000_000, 6) if number >= 0 else None


def _int(value: Any) -> int | None:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def _strings(value: Any) -> tuple[str, ...]:
    return tuple(str(v) for v in value) if isinstance(value, list) else ()


class OpenRouterProvider(OpenAIStyleProvider):
    """OpenRouter's OpenAI-compatible endpoint (not yet exercised against the live API)."""

    default_name = config.NAME
    default_base_url = config.BASE_URL
    api_key_env = config.API_KEY_ENV
    catalog = config.CATALOG
    supports_top_k = config.SUPPORTS_TOP_K

    def reported_cost(self, usage: Mapping[str, Any]) -> float | None:
        """OpenRouter returns what each request cost in ``usage.cost``, with every response and no extra parameter
        (https://openrouter.ai/docs/use-cases/usage-accounting, read 2026-12-20). The amount is in OpenRouter credits;
        that page does not state their dollar value, and Orqestra counts one credit as one US dollar."""
        cost = usage.get("cost")

        return float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost >= 0 else None

    def parse_listing(self, item: Mapping[str, Any]) -> ModelListing:
        pricing = item.get("pricing")
        pricing = pricing if isinstance(pricing, Mapping) else {}
        architecture = item.get("architecture")
        architecture = architecture if isinstance(architecture, Mapping) else {}
        top = item.get("top_provider")
        top = top if isinstance(top, Mapping) else {}
        name = item.get("name")
        created = item.get("created")

        return ModelListing(
            id=str(item["id"]),
            name=name if isinstance(name, str) else None,
            created=int(created) if isinstance(created, (int, float)) else None,
            context_length=_int(item.get("context_length")) or _int(top.get("context_length")),
            max_output_tokens=_int(top.get("max_completion_tokens")),
            input_price=per_million(pricing.get("prompt")),
            output_price=per_million(pricing.get("completion")),
            cached_input_price=per_million(pricing.get("input_cache_read")),
            supported_parameters=_strings(item.get("supported_parameters")),
            input_modalities=_strings(architecture.get("input_modalities")),
            output_modalities=_strings(architecture.get("output_modalities")),
            raw=dict(item),
        )

    async def alist_models(self) -> list[ModelListing]:
        """Every model, following the list's ``links.next`` pages (at most 20)."""
        listings: list[ModelListing] = []
        path, seen = config.MODELS_PATH, set()

        for _ in range(config.MAX_PAGES):
            body = await self.http.get_json_any(path)
            listings.extend(self._parse_page(body))
            links = body.get("links") if isinstance(body, Mapping) else None
            following = links.get("next") if isinstance(links, Mapping) else None

            if not isinstance(following, str) or not following or following in seen:
                break

            seen.add(following)
            path = following.removeprefix(config.API_PREFIX)  # the link is relative to the host; our base URL already ends in it

        return listings
