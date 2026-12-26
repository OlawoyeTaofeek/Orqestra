"""Provider-hosted tools: the model's own provider runs them (search, code), declared like any other tool.

    agent = oq.Agent(
        "openai:gpt-4o-mini",
        tools=[oq.hosted.web_search(fallback=oq.toolkit.web_search)],
    )

When the model's provider offers the tool (OpenAI Responses, Anthropic, Gemini), the request declares the provider's
own tool and the provider runs it: no extra key, nothing to host. Its sources come back as citations on the answer
(``result.citations``), and each search is charged in the response's usage (``usage.provider_data["hosted_tool_calls"]``
and its cost). When the provider has no such tool (Groq, Together, a local model), ``fallback`` is used instead, or the
agent refuses before calling the model if there is none.

| Tool | OpenAI (Responses) | Anthropic | Gemini |
|---|---|---|---|
| ``web_search`` | ``web_search`` | ``web_search_20250305`` | Google Search grounding |
| ``code_execution`` | ``code_interpreter`` | ``code_execution_20250825`` | code execution |
| ``file_search`` | ``file_search`` (your vector stores) | none | none |

Tool names and options were checked against each provider's documentation on 2026-12-18.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from orqestra.core.errors import ConfigurationError, UnsupportedFeatureError
from orqestra.core.types import ToolSpec

__all__ = ["HOSTED_SUPPORT", "HostedTool", "code_execution", "file_search", "web_search"]

#: Which providers run which hosted tool (provider adapter names).
HOSTED_SUPPORT: dict[str, frozenset[str]] = {
    "web_search": frozenset({"openai", "anthropic", "gemini"}),
    "code_execution": frozenset({"openai", "anthropic", "gemini"}),
    "file_search": frozenset({"openai"}),
}


@dataclass(frozen=True)
class HostedTool:
    """A tool the model's provider runs. Put it in ``tools=[...]``."""

    kind: str
    options: dict[str, Any] = field(default_factory=dict)
    fallback: Any = None
    providers: frozenset[str] | None = None

    @property
    def name(self) -> str:
        return self.kind

    @property
    def spec(self) -> ToolSpec:
        """The provider-neutral declaration; each adapter turns it into its provider's own tool."""
        return ToolSpec(name=self.kind, type="builtin", provider_data={"hosted": self.kind, "options": dict(self.options)})

    def supported_by(self, provider: str) -> bool:
        """The provider runs this tool, and it is one this tool may use (``providers=``)."""
        allowed = self.providers is None or provider in self.providers

        return allowed and provider in HOSTED_SUPPORT.get(self.kind, frozenset())

    def resolve(self, provider: str) -> Any:
        """This tool for ``provider``: itself when the provider runs it, else the fallback tool.

        Raises:
            UnsupportedFeatureError: The provider does not run it and there is no fallback.
        """
        if self.supported_by(provider):
            return self

        if self.fallback is not None:
            return self.fallback

        runs = ", ".join(sorted(HOSTED_SUPPORT[self.kind]))

        raise UnsupportedFeatureError(
            f"{provider} has no hosted {self.kind} (offered by {runs}). Pass a fallback: "
            f"oq.hosted.{self.kind}(fallback=...), e.g. oq.toolkit.web_search.",
            features=[f"hosted_{self.kind}"],
            provider=provider,
        )

    def __repr__(self) -> str:
        parts = [f"{k}={v!r}" for k, v in self.options.items()]

        if self.fallback is not None:
            parts.append(f"fallback={self.fallback!r}")

        if self.providers is not None:
            parts.append(f"providers={sorted(self.providers)!r}")

        return f"oq.hosted.{self.kind}({', '.join(parts)})"


def _only(providers: Sequence[str] | None) -> frozenset[str] | None:
    return frozenset(p.strip().lower() for p in providers) if providers is not None else None


def web_search(
    *,
    fallback: Any = None,
    providers: Sequence[str] | None = None,
    max_uses: int | None = None,
    allowed_domains: Sequence[str] | None = None,
    country: str | None = None,
    city: str | None = None,
) -> HostedTool:
    """The provider's own web search. Cost (2026-12-18): OpenAI and Anthropic $10 per 1,000 searches, Gemini $14 per
    1,000 queries after 5,000 free a month; plus the tokens of what it read.

    Args:
        fallback: The tool to use where the provider has no hosted search (``oq.toolkit.web_search``).
        providers: Use the hosted search only with these providers, the fallback elsewhere. For example
            ``["openai", "anthropic"]`` when your Gemini plan has no Google Search grounding (the free tier has none).
        max_uses: Most searches in one response (Anthropic; OpenAI takes it as ``max_tool_calls``).
        allowed_domains: Only these sites (OpenAI and Anthropic).
        country: Two letters, to localise results (``"NG"``, ``"KE"``; OpenAI and Anthropic).
        city: A city, with ``country``.
    """
    if max_uses is not None and max_uses < 1:
        raise ConfigurationError("max_uses must be at least 1.")

    options = {
        key: value
        for key, value in (("max_uses", max_uses), ("allowed_domains", list(allowed_domains) if allowed_domains else None), ("country", country), ("city", city))
        if value is not None
    }

    return HostedTool("web_search", options, fallback, _only(providers))


def code_execution(*, fallback: Any = None, providers: Sequence[str] | None = None) -> HostedTool:
    """The provider runs Python in its own sandbox (OpenAI code interpreter, Anthropic code execution, Gemini code
    execution). Cost (2026-12-18): Gemini none beyond tokens; Anthropic free hours then $0.05 an hour; OpenAI $0.03
    per 20-minute 1 GB session (not counted in usage yet)."""
    return HostedTool("code_execution", {}, fallback, _only(providers))


def file_search(*, vector_store_ids: Sequence[str], max_num_results: int | None = None, fallback: Any = None) -> HostedTool:
    """Search your OpenAI vector stores (OpenAI Responses only; $2.50 per 1,000 calls, 2026-12-18)."""
    if not vector_store_ids:
        raise ConfigurationError("file_search needs at least one vector_store_id.")

    options: dict[str, Any] = {"vector_store_ids": list(vector_store_ids)}

    if max_num_results is not None:
        options["max_num_results"] = max_num_results

    return HostedTool("file_search", options, fallback)
