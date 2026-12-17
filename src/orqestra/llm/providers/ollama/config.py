# src/orqestra/llm/providers/ollama/config.py
"""Facts about ollama that do not change per request: its address, how it differs from plain
OpenAI-style, and its model catalog (`models.json`, read the first time it is needed).

Provider-specific behaviour lives in the provider class; this file only holds the values.
"""

from __future__ import annotations

from orqestra.llm.capabilities import ModelCatalog

NAME = "ollama"
BASE_URL = "http://localhost:11434/v1"
REQUIRES_API_KEY: bool = False
REASONING_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high")

CATALOG = ModelCatalog.from_package(NAME, __name__.rpartition(".")[0])
