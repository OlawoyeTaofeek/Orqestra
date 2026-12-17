# src/orqestra/llm/providers/moonshotai/provider.py
"""Moonshot AI (Kimi) OpenAI-compatible endpoint (not yet exercised against the live API)."""

from __future__ import annotations

from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider
from orqestra.llm.providers.moonshotai import config

__all__ = ["MoonshotProvider"]


class MoonshotProvider(OpenAIStyleProvider):
    """Moonshot AI (Kimi) OpenAI-compatible endpoint (not yet exercised against the live API)."""

    default_name = config.NAME
    default_base_url = config.BASE_URL
    catalog = config.CATALOG
