# src/orqestra/llm/providers/anthropic/provider.py
"""Anthropic's native Messages API (``POST /v1/messages``)."""

from __future__ import annotations

from collections.abc import AsyncIterator

from orqestra.core.errors import InvalidResponseError
from orqestra.core.events import StreamEvent
from orqestra.core.types import ChatRequest, ChatResponse
from orqestra.llm.providers._base.base import BaseProvider
from orqestra.llm.providers.anthropic import config
from orqestra.llm.providers.anthropic.streaming import translate_stream
from orqestra.llm.providers.anthropic.translate import build_request, parse_message

__all__ = ["AnthropicProvider"]


class AnthropicProvider(BaseProvider):
    """Claude through Anthropic's own API, with thinking, prompt caching, PDFs and tool use.

    >>> llm = oq.LLM(models="anthropic:claude-sonnet-5-5")
    >>> llm.chat("Hello", reasoning="low").text

    Anthropic-only settings go in ``provider_options={"anthropic": {...}}`` and are merged into the
    request body (``{"betas": [...]}`` is sent as the ``anthropic-beta`` header instead).
    """

    default_name = config.NAME
    default_base_url = config.BASE_URL
    catalog = config.CATALOG

    def auth_headers(self) -> dict[str, str]:
        headers = {"anthropic-version": config.API_VERSION}

        if self.api_key:
            headers["x-api-key"] = self.api_key

        return headers

    async def chat(self, request: ChatRequest) -> ChatResponse:
        model = self.require_model(request)
        wire = build_request(
            request,
            model=model,
            name=self.name,
            max_output=self._max_output(model),
            stream=False,
        )
        data, headers = await self.http.post_json(
            config.PATH,
            wire.body,
            model=model,
            timeout=request.timeout,
            headers=wire.headers,
        )

        return parse_message(data, request, headers, name=self.name)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        model = self.require_model(request)
        wire = build_request(
            request,
            model=model,
            name=self.name,
            max_output=self._max_output(model),
            stream=True,
        )
        opened: dict[str, str] = {}

        chunks = self.http.stream_sse(
            config.PATH,
            wire.body,
            model=model,
            timeout=request.timeout,
            headers=wire.headers,
            on_headers=opened.update,
        )

        async for event in translate_stream(
            chunks,
            provider=self.name,
            model=model,
            request_id=request.request_id,
            headers=opened,
        ):
            yield event

    async def count_tokens(self, request: ChatRequest) -> int:
        """Input tokens ``request`` would use, from Anthropic's free ``/messages/count_tokens`` endpoint (no generation, no charge).

        Use it to check a prompt against the context window or a budget before sending it.
        """
        model = self.require_model(request)
        wire = build_request(request, model=model, name=self.name, max_output=self._max_output(model), stream=False)
        allowed = ("model", "messages", "system", "tools", "tool_choice", "thinking", "output_config")
        body = {key: value for key, value in wire.body.items() if key in allowed}
        data, _ = await self.http.post_json(
            "/messages/count_tokens", body, model=model, timeout=request.timeout, headers=wire.headers
        )
        count = data.get("input_tokens")

        if not isinstance(count, int):
            raise InvalidResponseError(f"{self.name} returned no token count.", provider=self.name, model=model)

        return count

    def _max_output(self, model: str) -> int | None:
        return self.capabilities(model).max_output_tokens
