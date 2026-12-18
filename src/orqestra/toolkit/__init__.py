"""Ready-made tools: web search, reading pages, Wikipedia, arXiv, files, JSON and CSV questions, time, arithmetic,
HTTP APIs, asking a person, speech to text, a typed finish, and service bundles (Tavily, Exa, Firecrawl).

    agent = oq.Agent(
        "openai:gpt-4o-mini",
        tools=[oq.toolkit.web_search, oq.toolkit.read_page, oq.toolkit.calculator],
    )

Every tool follows the same rules as your own: typed arguments, a timeout, a size limit on results, side effects
declared. Anything fetched from outside is shown to the model as untrusted data and kept as the run's citations
(``result.citations``). Paid services reserve their cost on the run's budget before they are called.

Tools with options are ready as they are, and can be called to configure a copy:
``oq.toolkit.web_search(backend="tavily")``, ``oq.toolkit.wikipedia(language="sw")``.
"""

from __future__ import annotations

from typing import Any

from orqestra.toolkit import testing as testing  # oq.toolkit.testing; not re-exported at the top level
from orqestra.toolkit._net import BlockedAddressError, FetchError
from orqestra.toolkit._tool import PER_USER, ConfigurableTool
from orqestra.toolkit.bundles import ServiceError, ToolBundle, exa, firecrawl, tavily
from orqestra.toolkit.data import QueryError, csv_query, json_query, query_json
from orqestra.toolkit.everyday import CalculationError, calculate, calculator, current_time, finish, http_request
from orqestra.toolkit.files import FileToolError, edit_file, files, glob, grep, list_dir, read_file, write_file
from orqestra.toolkit.human import NoOneToAskError, ask_user, transcribe
from orqestra.toolkit.page import read_page
from orqestra.toolkit.research import Paper, arxiv, wikipedia
from orqestra.toolkit.sandbox import docker_available, run_python
from orqestra.toolkit.search import Brave, DuckDuckGo, Exa, Firecrawl, SearchBackend, SearchError, SearchHit, SearXNG, Tavily, web_search

__all__ = [
    "BlockedAddressError",
    "Brave",
    "CalculationError",
    "ConfigurableTool",
    "DuckDuckGo",
    "Exa",
    "FetchError",
    "FileToolError",
    "Firecrawl",
    "NoOneToAskError",
    "PER_USER",
    "Paper",
    "QueryError",
    "SearXNG",
    "SearchBackend",
    "SearchError",
    "SearchHit",
    "ServiceError",
    "Tavily",
    "ToolBundle",
    "all_safe",
    "arxiv",
    "ask_user",
    "calculate",
    "calculator",
    "csv_query",
    "current_time",
    "edit_file",
    "exa",
    "files",
    "finish",
    "firecrawl",
    "glob",
    "grep",
    "http_request",
    "json_query",
    "list_dir",
    "query_json",
    "read_file",
    "read_page",
    "run_python",
    "docker_available",
    "tavily",
    "transcribe",
    "web_search",
    "wikipedia",
    "write_file",
]


def all_safe() -> list[Any]:
    """Every ready tool that changes nothing, needs no approval and no folder: web search (the first service with a key,
    else DuckDuckGo; paid searches count in the budget), pages, Wikipedia, arXiv, the time (UTC) and the calculator.
    What they fetch is still marked untrusted."""
    return [web_search, read_page, wikipedia, arxiv, current_time, calculator]
