# src/orqestra/llm/providers/mistral/provider.py
"""Mistral's OpenAI-compatible endpoint (not yet exercised against the live API)."""

from __future__ import annotations

from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider

__all__ = ["MistralProvider"]


class MistralProvider(OpenAIStyleProvider):
    """Mistral's OpenAI-compatible endpoint (not yet exercised against the live API)."""

    default_name = "mistral"
    default_base_url = "https://api.mistral.ai/v1"
