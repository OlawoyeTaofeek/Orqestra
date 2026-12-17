# src/orqestra/llm/providers/gemini/provider.py
"""Google's native Gemini API (``models/{model}:generateContent``)."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator

from orqestra.core.errors import InvalidResponseError
from orqestra.core.events import StreamEvent
from orqestra.core.types import ChatRequest, ChatResponse
from orqestra.llm.providers._base.base import BaseProvider
from orqestra.llm.providers.gemini import config
from orqestra.llm.providers.gemini.streaming import translate_stream
from orqestra.llm.providers.gemini.translate import build_request, parse_response

__all__ = ["GeminiProvider"]


class GeminiProvider(BaseProvider):
    """Gemini through Google's own API, with thinking, tools, structured output, images, audio, video and PDFs.

    >>> llm = oq.LLM(models="gemini:gemini-3.8-flash")
    >>> llm.chat("Hello", reasoning="low").text

    The key is read from ``GEMINI_API_KEY``, then ``GOOGLE_API_KEY``. Gemini-only settings go in
    ``provider_options={"gemini": {...}}`` and are merged into the request body (``{"tools": [...]}`` is added to
    the tools you pass, for example ``{"googleSearch": {}}``).
    """

    default_name = config.NAME
    default_base_url = config.BASE_URL
    api_key_env = config.KEY_ENVS[0]
    catalog = config.CATALOG

    def _key_from_environment(self) -> str | None:
        for variable in config.KEY_ENVS:
            value = os.environ.get(variable)

            if value:
                return value

        return None

    def auth_headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.api_key} if self.api_key else {}

    @staticmethod
    def _path(model: str, action: str) -> str:
        name = config.model_id(model)
        base = name if name.startswith("tunedModels/") else f"models/{name}"

        return f"{base}:{action}"

    async def chat(self, request: ChatRequest) -> ChatResponse:
        model = self.require_model(request)
        body = build_request(request, model=model, name=self.name)
        data, headers = await self.http.post_json(
            self._path(model, "generateContent"),
            body,
            model=model,
            timeout=request.timeout,
        )

        return parse_response(data, request, headers, name=self.name)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        model = self.require_model(request)
        body = build_request(request, model=model, name=self.name)
        opened: dict[str, str] = {}

        chunks = self.http.stream_sse(
            f"{self._path(model, 'streamGenerateContent')}?alt=sse",
            body,
            model=model,
            timeout=request.timeout,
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
        """Input tokens ``request`` would use, from Google's free ``countTokens`` endpoint (no generation).

        Use it to check a prompt against the context window or a budget before sending it.
        """
        model = self.require_model(request)
        body = build_request(request, model=model, name=self.name)
        wrapped = {
            "generateContentRequest": {
                "model": f"models/{config.model_id(model)}",
                **body,
            }
        }
        data, _ = await self.http.post_json(
            self._path(model, "countTokens"),
            wrapped,
            model=model,
            timeout=request.timeout,
        )
        count = data.get("totalTokens")

        if not isinstance(count, int):
            raise InvalidResponseError(
                f"{self.name} returned no token count.", provider=self.name, model=model
            )

        return count
