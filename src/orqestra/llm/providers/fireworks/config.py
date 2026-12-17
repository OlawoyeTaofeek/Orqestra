# src/orqestra/llm/providers/fireworks/config.py
"""Facts about fireworks that do not change per request: its address, how it differs from plain
OpenAI-style, and its model catalog (`models.json`, read the first time it is needed).

Provider-specific behaviour lives in the provider class; this file only holds the values.
"""

from __future__ import annotations

from orqestra.llm.capabilities import ModelCatalog

NAME = "fireworks"
BASE_URL = "https://api.fireworks.ai/inference/v1"
SUPPORTS_TOP_K: bool = True

CATALOG = ModelCatalog.from_package(NAME, __name__.rpartition(".")[0])
