"""A vLLM preset; any vLLM server already works as an OpenAI-compatible provider in llm.yml.

PLANNED, NOT BUILT (Stage 1). Importing this module raises ``ModuleNotBuiltError`` (an ``ImportError``).
"""

from orqestra.core.errors import raise_not_built

raise_not_built('orqestra.llm.providers.vllm', 'a vLLM preset; any vLLM server already works as an OpenAI-compatible provider in llm.yml', 'Stage 1')
