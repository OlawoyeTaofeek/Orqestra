# src/orqestra/llm/providers/xai/provider.py
"""xAI's OpenAI-compatible endpoint (not yet exercised against the live API)."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider
from orqestra.llm.providers.xai import config

__all__ = ["XAIProvider"]


class XAIProvider(OpenAIStyleProvider):
    """xAI's OpenAI-compatible endpoint (not yet exercised against the live API)."""

    default_name = config.NAME
    default_base_url = config.BASE_URL
    catalog = config.CATALOG

    def reported_cost(self, usage: Mapping[str, Any]) -> float | None:
        """xAI returns each request's cost in ``usage.cost_in_usd_ticks`` (10,000,000,000 ticks to the dollar), or
        ``usage.cost_in_nano_usd`` (https://docs.grok.com/docs/api-reference, read 2026-12-19)."""
        ticks, nano = usage.get("cost_in_usd_ticks"), usage.get("cost_in_nano_usd")

        if isinstance(ticks, int) and not isinstance(ticks, bool) and ticks >= 0:
            return float(Decimal(ticks) / Decimal(10_000_000_000))

        if isinstance(nano, int) and not isinstance(nano, bool) and nano >= 0:
            return float(Decimal(nano) / Decimal(1_000_000_000))

        return None
