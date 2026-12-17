# src/orqestra/llm/providers/together/provider.py
"""Together AI's OpenAI-compatible endpoint.

``await provider.refresh_prices()`` reads Together's own model list (``GET /v1/models``, a plain JSON array) with each
model's type, context length and price. Together's list gives prices as numbers per million tokens (its catalog page
uses the same unit; the API reference does not state it, so a first live run should confirm it). Prices are only
kept for text and embedding models: image, audio and video models are billed per image, per minute or per megapixel,
which one input and one output price cannot express, so those stay unpriced.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from orqestra.llm.listing import ModelListing
from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider
from orqestra.llm.providers.together import config

__all__ = ["TogetherProvider"]

_KIND = {"chat": "chat", "language": "chat", "code": "chat", "image": "image", "embedding": "embedding", "moderation": "moderation", "rerank": "rerank"}
_TOKEN_PRICED = ("chat", "embedding")


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 else None


class TogetherProvider(OpenAIStyleProvider):
    """Together AI's OpenAI-compatible endpoint."""

    default_name = config.NAME
    default_base_url = config.BASE_URL
    catalog = config.CATALOG
    supports_embeddings = True
    supports_top_k = config.SUPPORTS_TOP_K
    supports_regex = True  # Together: every model with JSON mode also supports regex mode (docs.together.ai/docs/json-mode)

    def parse_listing(self, item: Mapping[str, Any]) -> ModelListing:
        kind = _KIND.get(str(item.get("type") or ""))
        pricing = item.get("pricing")
        pricing = pricing if isinstance(pricing, Mapping) else {}
        priced = kind in _TOKEN_PRICED
        context = item.get("context_length")
        name = item.get("display_name")
        owner = item.get("organization")
        created = item.get("created")

        return ModelListing(
            id=str(item["id"]),
            name=name if isinstance(name, str) else None,
            kind=kind,
            owned_by=owner if isinstance(owner, str) else None,
            created=int(created) if isinstance(created, (int, float)) else None,
            context_length=int(context) if isinstance(context, (int, float)) and context > 0 else None,
            input_price=_number(pricing.get("input")) if priced else None,
            output_price=_number(pricing.get("output")) if priced else None,
            cached_input_price=_number(pricing.get("cached_input")) if priced else None,
            raw=dict(item),
        )
