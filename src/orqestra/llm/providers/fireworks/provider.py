# src/orqestra/llm/providers/fireworks/provider.py
"""Fireworks AI's OpenAI-compatible endpoint (not yet exercised against the live API)."""

from __future__ import annotations

from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider

__all__ = ["FireworksProvider"]


class FireworksProvider(OpenAIStyleProvider):
    """Fireworks AI's OpenAI-compatible endpoint (not yet exercised against the live API)."""

    default_name = "fireworks"
    default_base_url = "https://api.fireworks.ai/inference/v1"
    supports_top_k = True
