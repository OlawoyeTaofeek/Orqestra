# src/orqestra/llm/providers/groq/config.py
"""Facts about groq that do not change per request: its address, how it differs from plain
OpenAI-style, and its model catalog (`models.json`, read the first time it is needed).

Provider-specific behaviour lives in the provider class; this file only holds the values.
"""

from __future__ import annotations

from orqestra.llm.capabilities import ModelCatalog

NAME = "groq"
BASE_URL = "https://api.groq.com/openai/v1"
REASONING_EFFORTS: tuple[str, ...] = ("none", "default", "low", "medium", "high")
MAX_TOKENS_PARAM: str = "max_completion_tokens"

CATALOG = ModelCatalog.from_package(NAME, __name__.rpartition(".")[0])