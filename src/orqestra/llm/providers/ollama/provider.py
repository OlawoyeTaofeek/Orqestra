# src/orqestra/llm/providers/ollama/provider.py
"""A local (or remote) Ollama server through its OpenAI-compatible endpoint. Needs no API key."""

from __future__ import annotations

from orqestra.llm.providers._base.openai_style import OpenAIStyleProvider

__all__ = ["OllamaProvider"]


class OllamaProvider(OpenAIStyleProvider):
    """A local (or remote) Ollama server through its OpenAI-compatible endpoint. Needs no API key."""

    default_name = "ollama"
    default_base_url = "http://localhost:11434/v1"
    requires_api_key = False
    reasoning_efforts = ("none", "low", "medium", "high")
