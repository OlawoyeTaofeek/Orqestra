# src/orqestra/llm/providers/qwen/config.py
"""Facts about Qwen (Alibaba Cloud Model Studio, also called DashScope) that do not change per request:
its addresses, and its model catalog (`models.json`, read the first time it is needed).

Provider-specific behaviour lives in the provider class; this file only holds the values.
"""

from __future__ import annotations

from orqestra.llm.capabilities import ModelCatalog

NAME = "qwen"
API_KEY_ENV = "DASHSCOPE_API_KEY"

#: OpenAI-compatible base URL per region (checked against Alibaba Cloud's "base URL" page, 2026-10-27).
#: An API key only works in the region it was created in; a mismatch gives a 401.
REGION_URLS: dict[str, str] = {
    "intl": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",  # Singapore
    "us": "https://dashscope-us.aliyuncs.com/compatible-mode/v1",  # Virginia
    "cn": "https://dashscope.aliyuncs.com/compatible-mode/v1",  # Beijing
    "hk": "https://cn-hongkong.dashscope.aliyuncs.com/compatible-mode/v1",  # Hong Kong
}
DEFAULT_REGION = "intl"
BASE_URL = REGION_URLS[DEFAULT_REGION]

CATALOG = ModelCatalog.from_package(NAME, __name__.rpartition(".")[0])
