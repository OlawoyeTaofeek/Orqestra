# src/orqestra/llm/providers/openai/responses.py
"""OpenAI's Responses API (``POST /v1/responses``): the default way to reach OpenAI."""

from __future__ import annotations

from collections.abc import AsyncIterator

from orqestra.core.events import StreamEvent
from orqestra.core.types import ChatRequest, ChatResponse
from orqestra.llm.providers._base.base import BaseProvider
from orqestra.llm.providers.openai import config
from orqestra.llm.providers.openai.responses_stream import translate_stream
from orqestra.llm.providers.openai.responses_translate import (
    build_request,
    parse_response,
)

__all__ = ["OpenAIResponsesProvider"]

PATH = "/responses"


class OpenAIResponsesProvider(BaseProvider):
    """OpenAI through the Responses API, with reasoning, tools, structured output, images and PDFs.

    >>> llm = oq.LLM(models="openai:gpt-5.5")
    >>> llm.chat("Hello", reasoning="low").text

    Nothing is stored on OpenAI's side unless you ask (``provider_options={"openai": {"store": True}}``): the
    whole conversation is sent each time. OpenAI-only features go in ``provider_options={"openai": {...}}``
    and are merged into the request body (``{"tools": [{"type": "web_search"}]}`` is added to the tools you pass).

    ``openai_chat:`` keeps the older Chat Completions route (audio input, ``stop``, ``seed``, penalties).
    """

    default_name = config.NAME
    default_base_url = config.BASE_URL
    catalog = config.CATALOG

    def _wire(
        self, request: ChatRequest, *, stream: bool
    ) -> tuple[str, dict[str, object]]:
        model = self.require_model(request)
        info = self.capabilities(model)
        body = build_request(
            request,
            model=model,
            name=self.name,
            efforts=self.catalog_reasoning_efforts(model),
            reasoning_model=info.reasoning,
            stream=stream,
        )

        return model, body

    async def chat(self, request: ChatRequest) -> ChatResponse:
        model, body = self._wire(request, stream=False)
        data, headers = await self.http.post_json(
            PATH, body, model=model, timeout=request.timeout
        )

        return parse_response(data, request, headers, name=self.name)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        model, body = self._wire(request, stream=True)
        opened: dict[str, str] = {}

        chunks = self.http.stream_sse(
            PATH, body, model=model, timeout=request.timeout, on_headers=opened.update
        )

        async for event in translate_stream(
            chunks,
            provider=self.name,
            model=model,
            request_id=request.request_id,
            headers=opened,
        ):
            yield event
