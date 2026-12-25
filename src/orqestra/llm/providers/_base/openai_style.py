# src/orqestra/llm/providers/_base/openai_style.py
"""The OpenAI-style wire format (Chat Completions): ``POST /chat/completions``.

Most providers copied this format: Groq, Together, Ollama, DeepSeek, Fireworks, Mistral,
Moonshot, OpenRouter, xAI, Hugging Face, vLLM, LM Studio, and OpenAI itself. ``OpenAIStyleProvider``
implements it once. Each provider package (``providers/groq``, ``providers/ollama`` ...) is a
small subclass that sets its address and the few places where it differs.

OpenAI's own newer API (Responses) is a different wire format with its own adapter in
``providers/openai/``; this class covers Chat Completions only.

Strictness
----------
Parameters the provider cannot honour raise ``UnsupportedParameterError`` instead of being
silently dropped: ``top_k`` where unsupported, an unknown reasoning effort,
``reasoning.budget_tokens``. ``provider_options[<name>]`` is merged into the request body
as-is for anything provider-specific.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

from orqestra.core.blocks import (
    AudioPart,
    ImagePart,
    ReasoningPart,
    Refusal,
    TextPart,
    ToolCall,
)
from orqestra.core.errors import (
    InvalidRequestError,
    InvalidResponseError,
    OrqestraError,
    StreamInterruptedError,
    UnsupportedFeatureError,
    UnsupportedParameterError,
    error_from_exception,
    error_from_response,
)
from orqestra.core.events import (
    ReasoningDelta,
    RefusalDelta,
    StreamEnd,
    StreamEvent,
    StreamStart,
    TextDelta,
    ToolCallDelta,
    ToolCallStart,
    UsageEvent,
)
from orqestra.core.messages import (
    AIMessage,
    DeveloperMessage,
    HumanMessage,
    Message,
    SystemMessage,
    ToolMessage,
)
from orqestra.core.types import ChatRequest, ChatResponse, EmbeddingRequest, EmbeddingResponse, FinishReason
from orqestra.core.usage import Usage
from orqestra.llm.listing import ModelListing
from orqestra.llm.price_sources import PriceLookup, live
from orqestra.llm.providers._base.base import BaseProvider

__all__ = ["OpenAIStyleProvider"]

_FINISH: dict[str, FinishReason] = {
    "stop": "stop",
    "length": "length",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "content_filter": "content_filter",
}


class OpenAIStyleProvider(BaseProvider):
    """Chat Completions adapter. Subclass it to set defaults, or use it directly with ``base_url=``.

    >>> llm = OpenAIStyleProvider(name="vllm", base_url="http://gpu-box:8000/v1", api_key="x")

    Class attributes describing provider quirks (override in a subclass):
        reasoning_efforts: Accepted ``reasoning.effort`` values (anything else raises). A model whose catalog
            entry lists its own levels uses those instead.
        max_tokens_param: Name of the output-limit field (``max_tokens`` or ``max_completion_tokens``).
        supports_top_k: Sends ``top_k``; otherwise a request that sets it raises.
        developer_role: Sends ``DeveloperMessage`` as the ``developer`` role (otherwise as ``system``).
        supports_regex: Constrains output with ``response_format={'type': 'regex', 'pattern': ...}`` (Together); otherwise a regex request raises.
        stream_usage: Asks for token usage in streams (``stream_options.include_usage``).
        reasoning_fields: Response fields that carry the model's reasoning text.
    """

    default_name = "openai_style"
    reasoning_efforts: tuple[str, ...] = ("low", "medium", "high")
    max_tokens_param = "max_tokens"
    supports_top_k = False
    developer_role = False
    stream_usage = True
    reasoning_fields: tuple[str, ...] = ("reasoning_content", "reasoning")
    path = "/chat/completions"
    supports_regex = False
    supports_embeddings = False  # opt in on providers that serve POST /embeddings

    # ================================================================ request
    def build_payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        """The JSON body for ``request``. Raises ``UnsupportedParameterError`` for what cannot be honoured."""
        model = self.require_model(request)
        payload: dict[str, Any] = {"model": model, "messages": self.convert_messages(request.messages)}

        def put(key: str, value: Any) -> None:
            if value is not None:
                payload[key] = value

        put("temperature", request.temperature)
        put("top_p", request.top_p)
        put(self.max_tokens_param, request.max_tokens)
        put("seed", request.seed)
        put("presence_penalty", request.presence_penalty)
        put("frequency_penalty", request.frequency_penalty)
        put("user", request.user)

        if request.stop:
            payload["stop"] = list(request.stop)

        if request.top_k is not None:
            if not self.supports_top_k:
                raise UnsupportedParameterError(
                    f"{self.name} does not accept top_k. Remove it, or pass it in provider_options['{self.name}'] if your server supports it.",
                    parameter="top_k",
                    provider=self.name,
                    model=model,
                )

            payload["top_k"] = request.top_k

        if request.tools:
            payload["tools"] = [self.convert_tool(tool) for tool in request.tools]
            payload["tool_choice"] = self.convert_tool_choice(request)

            if request.parallel_tool_calls is not None:
                payload["parallel_tool_calls"] = request.parallel_tool_calls

        fmt = request.response_format

        if fmt.type == "json_object":
            payload["response_format"] = {"type": "json_object"}
        elif fmt.type == "regex":
            if not self.supports_regex:
                raise UnsupportedFeatureError(
                    f"{self.name} cannot constrain output with a regex. Use a json schema, or a provider that can (Together).",
                    features=["regex_output"],
                    provider=self.name,
                    model=model,
                )

            payload["response_format"] = {"type": "regex", "pattern": fmt.pattern}
        elif fmt.type == "json_schema":
            body: dict[str, Any] = {"name": fmt.name, "schema": fmt.provider_schema(), "strict": fmt.strict}

            if fmt.description:
                body["description"] = fmt.description

            payload["response_format"] = {"type": "json_schema", "json_schema": body}

        self._apply_reasoning(request, payload, model)

        if stream:
            payload["stream"] = True

            if self.stream_usage:
                payload["stream_options"] = {"include_usage": True}

        payload.update(request.options_for(self.name))

        return payload

    def _apply_reasoning(self, request: ChatRequest, payload: dict[str, Any], model: str) -> None:
        reasoning = request.reasoning

        if reasoning.is_empty:
            return

        efforts = self.catalog_reasoning_efforts(model) or self.reasoning_efforts
        effort = reasoning.require_effort(efforts, provider=self.name, model=model)

        if effort is not None:
            payload["reasoning_effort"] = effort

        for field_name in ("budget_tokens", "summary", "include_thoughts"):
            if getattr(reasoning, field_name) is not None:
                raise UnsupportedParameterError(
                    f"{self.name} does not support reasoning.{field_name}. Use reasoning effort ({', '.join(efforts)}), "
                    f"or pass provider-specific fields in provider_options['{self.name}'].",
                    parameter=f"reasoning.{field_name}",
                    provider=self.name,
                    model=model,
                )

    # ------------------------------------------------------------- messages
    def convert_messages(self, messages: Sequence[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []

        for message in messages:
            if isinstance(message, (SystemMessage, DeveloperMessage)):
                role = "developer" if isinstance(message, DeveloperMessage) and self.developer_role else "system"
                out.append({"role": role, "content": _text_only(message, "system")})
            elif isinstance(message, HumanMessage):
                out.append({"role": "user", "content": self._user_content(message)})
            elif isinstance(message, AIMessage):
                out.append(self._assistant(message))
            elif isinstance(message, ToolMessage):
                out.append({"role": "tool", "tool_call_id": message.tool_call_id, "content": _text_only(message, "tool result")})
            else:  # pragma: no cover - the Message union is closed
                raise InvalidRequestError(f"Cannot send a {type(message).__name__} to {self.name}.", provider=self.name)

        return out

    def _user_content(self, message: HumanMessage) -> str | list[dict[str, Any]]:
        parts = message.parts

        if all(isinstance(part, TextPart) for part in parts):
            return "\n".join(part.text for part in parts if isinstance(part, TextPart))

        content: list[dict[str, Any]] = []

        for part in parts:
            if isinstance(part, TextPart):
                content.append({"type": "text", "text": part.text})
            elif isinstance(part, ImagePart):
                if part.source_type == "file_id":
                    image: dict[str, Any] = {"url": part.data}
                else:
                    image = {"url": part.to_url()}

                if part.detail != "auto":
                    image["detail"] = part.detail

                content.append({"type": "image_url", "image_url": image})
            elif isinstance(part, AudioPart) and part.source_type == "base64":
                content.append({"type": "input_audio", "input_audio": {"data": part.data, "format": part.format or _audio_format(part.media_type)}})
            else:
                raise InvalidRequestError(
                    f"{self.name} cannot read '{part.type}' content through Chat Completions.", provider=self.name
                )

        return content

    def _assistant(self, message: AIMessage) -> dict[str, Any]:
        text = "".join(part.text for part in message.parts if isinstance(part, TextPart))
        entry: dict[str, Any] = {"role": "assistant", "content": text or (None if message.tool_calls else "")}

        if message.tool_calls:
            entry["tool_calls"] = [
                {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments_json()}}
                for call in message.tool_calls
            ]

        return entry

    # ---------------------------------------------------------------- tools
    @staticmethod
    def convert_tool(tool: Any) -> dict[str, Any]:
        function: dict[str, Any] = {"name": tool.name, "description": tool.description, "parameters": tool.parameters}

        if tool.strict is not None:
            function["strict"] = tool.strict

        return {"type": "function", "function": function}

    @staticmethod
    def convert_tool_choice(request: ChatRequest) -> Any:
        choice = request.tool_choice

        if choice.mode == "tool":
            return {"type": "function", "function": {"name": choice.name}}

        return choice.mode

    # =============================================================== response
    def parse_response(self, data: Mapping[str, Any], request: ChatRequest, headers: Mapping[str, str]) -> ChatResponse:
        model = self.require_model(request)
        choices = data.get("choices")

        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise InvalidResponseError(
                f"{self.name} returned no choices.", provider=self.name, model=model, raw_error=json.dumps(data)[:300]
            )

        choice = choices[0]
        raw = choice.get("message") or {}
        content: list[Any] = []

        for key in self.reasoning_fields:
            text = raw.get(key)

            if isinstance(text, str) and text:
                content.append(ReasoningPart(text=text))
                break

        content.extend(_text_parts(raw.get("content")))
        calls = [self._tool_call(item) for item in raw.get("tool_calls") or []]
        refusal = raw.get("refusal")
        message = AIMessage(content, tool_calls=calls, refusal=Refusal(reason=refusal) if refusal else None)
        finish = _FINISH.get(str(choice.get("finish_reason") or "stop"), "other")

        if calls and finish == "stop":
            finish = "tool_calls"
        elif refusal and finish == "stop":
            finish = "refusal"

        lowered = {key.lower(): value for key, value in headers.items()}

        return ChatResponse(
            id=data.get("id"),
            request_id=request.request_id,
            provider_request_id=lowered.get("x-request-id"),
            model=str(data.get("model") or model),
            provider=self.name,
            message=message,
            finish_reason=finish,
            usage=self._usage(data),
            provider_data={k: data[k] for k in ("system_fingerprint", "service_tier") if k in data},
        )

    @staticmethod
    def _tool_call(item: Mapping[str, Any]) -> ToolCall:
        function = item.get("function") or {}

        return ToolCall.from_arguments(
            str(function.get("name") or "unknown"), function.get("arguments"), id=item.get("id") or None
        )

    async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """Vectors from ``POST /embeddings`` (the standard OpenAI-style shape), in input order.

        Only providers that set ``supports_embeddings = True`` serve it; the others raise ``UnsupportedFeatureError``
        before any network call.
        """
        if not request.model:
            raise InvalidRequestError("This request has no model.", provider=self.name)

        model = request.model

        if not self.supports_embeddings:
            raise UnsupportedFeatureError(
                f"{self.name} has no embeddings endpoint in Orqestra. Use a provider that does (OpenAI, Together, Mistral, Fireworks, Qwen, Ollama, Hugging Face).",
                features=["embeddings"],
                provider=self.name,
                model=model,
            )

        payload: dict[str, Any] = {"model": model, "input": list(request.input)}

        if request.dimensions is not None:
            payload["dimensions"] = request.dimensions

        if request.user:
            payload["user"] = request.user

        payload.update(request.provider_options.get(self.name, {}))
        started = time.perf_counter()
        body, headers = await self.http.post_json("/embeddings", payload, model=model, timeout=request.timeout)
        rows = body.get("data")

        if not isinstance(rows, list) or len(rows) != len(request.input):
            raise InvalidResponseError(
                f"{self.name} returned {len(rows) if isinstance(rows, list) else 'no'} embeddings for {len(request.input)} inputs.",
                provider=self.name,
                model=model,
            )

        ordered = sorted(rows, key=lambda row: row.get("index", 0) if isinstance(row, dict) else 0)  # the service may reorder
        vectors = [[float(x) for x in row["embedding"]] for row in ordered]
        usage = body.get("usage") or {}
        tokens = usage.get("prompt_tokens") or usage.get("total_tokens") or 0
        price = self.price(model)
        cost = (tokens * price.input / 1_000_000) if price is not None and tokens else None

        return EmbeddingResponse(
            embeddings=vectors,
            model=str(body.get("model") or model),
            provider=self.name,
            usage={"input_tokens": tokens, "cost_usd": cost},
            request_id=request.request_id,
            provider_request_id=headers.get("x-request-id") or headers.get("request-id"),
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._listings: dict[str, ModelListing] = {}

    async def alist_models(self) -> list[ModelListing]:
        """The models this service says it can serve right now (``GET /models``).

        Two shapes exist: ``{"data": [...]}`` (OpenAI and most) and a bare ``[...]`` (Together). Each entry needs an
        ``id``; a provider that adds prices or limits overrides ``parse_listing``. Needs the network and a valid key.
        """
        return self._parse_page(await self.http.get_json_any("/models"))

    def _parse_page(self, body: Any) -> list[ModelListing]:
        data = body.get("data") if isinstance(body, Mapping) else body

        if not isinstance(data, list):
            raise InvalidResponseError(f"{self.name} answered /models in a shape Orqestra cannot read.", provider=self.name)

        return [self.parse_listing(item) for item in data if isinstance(item, Mapping) and isinstance(item.get("id"), str)]

    async def refresh_prices(self) -> list[ModelListing]:
        """Fetch the live list once and keep it: ``price()`` then answers from it for any model it lists.

        Order of truth for a price: your override (``llm.yml`` or ``prices=``), then this live list, then the shipped
        ``models.json``. Call it once at start-up; a failure leaves the shipped catalog in charge.
        """
        listings = await self.alist_models()
        self._listings = {listing.id: listing for listing in listings}

        return listings

    def listing(self, model: str) -> ModelListing | None:
        """The live entry for ``model`` (after ``refresh_prices()``), or ``None``."""
        return self._listings.get(model)

    def _usage(self, body: Mapping[str, Any]) -> Usage:
        """The usage in a response body or stream chunk, with the service tier that served it and any cost the
        provider reported (``reported_cost``)."""
        raw = dict(body.get("usage") or {})

        if body.get("service_tier") is not None and "service_tier" not in raw:
            raw["service_tier"] = body["service_tier"]

        usage = Usage.from_provider(raw, provider="openai")
        cost = self.reported_cost(raw)

        return usage if cost is None else usage.evolve(cost_usd=cost, price_source="provider")

    def reported_cost(self, usage: Mapping[str, Any]) -> float | None:
        """The cost in US dollars the provider reported for this call, for providers that report one (default: none)."""
        return None

    def priced(self, model: str) -> PriceLookup:
        """Your override, else the live list (after ``refresh_prices()``), else the shared lists (LiteLLM, ``models.json``)."""
        override = self._override_price(model)

        if override.price is not None:
            return override

        listing = self._listings.get(model)

        if listing is not None and listing.kind in (None, "chat", "embedding"):
            found = live(listing.to_price())

            if found.price is not None:
                return found

        return self.shared_price(model)

    def parse_listing(self, item: Mapping[str, Any]) -> ModelListing:
        """One ``/models`` entry as a ``ModelListing``. Override where a service sends more than the standard fields."""
        owner = item.get("owned_by")

        return ModelListing(id=str(item["id"]), owned_by=owner if isinstance(owner, str) else None, raw=dict(item))

    async def chat(self, request: ChatRequest) -> ChatResponse:
        model = self.require_model(request)
        payload = self.build_payload(request, stream=False)
        data, headers = await self.http.post_json(self.path, payload, model=model, timeout=request.timeout)

        return self.parse_response(data, request, headers)

    # ================================================================= stream
    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        model = self.require_model(request)
        payload = self.build_payload(request, stream=True)
        started = False
        finished = False  # the server said it was done: a finish_reason, or [DONE] (some servers send only one of them)
        seen_calls: set[int] = set()
        finish: FinishReason = "stop"
        usage: Usage | None = None
        text_so_far: list[str] = []
        headers_box: dict[str, str] = {}

        def mark_done() -> None:
            nonlocal finished
            finished = True

        def remember(headers: Mapping[str, str]) -> None:
            headers_box.update({k.lower(): v for k, v in headers.items()})

        try:
            async for chunk in self.http.stream_sse(
                self.path, payload, model=model, timeout=request.timeout, on_headers=remember, on_done=mark_done
            ):
                error = chunk.get("error")

                if error:
                    message = error.get("message", "stream error") if isinstance(error, Mapping) else str(error)
                    code = error.get("code") or error.get("type") if isinstance(error, Mapping) else None

                    raise error_from_response(str(message), code=str(code) if code else None, provider=self.name, model=model)

                if not started:
                    started = True

                    yield StreamStart(
                        id=chunk.get("id"),
                        model=str(chunk.get("model") or model),
                        provider=self.name,
                        request_id=headers_box.get("x-request-id") or request.request_id,
                    )

                if chunk.get("usage"):
                    usage = self._usage(chunk)

                    yield UsageEvent(usage=usage, cumulative=True)

                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}

                    for key in self.reasoning_fields:
                        piece = delta.get(key)

                        if isinstance(piece, str) and piece:
                            yield ReasoningDelta(text=piece)
                            break

                    text = delta.get("content")

                    if isinstance(text, str) and text:
                        text_so_far.append(text)

                        yield TextDelta(text=text)

                    if delta.get("refusal"):
                        yield RefusalDelta(text=str(delta["refusal"]))

                    for call in delta.get("tool_calls") or []:
                        index = int(call.get("index", 0))
                        function = call.get("function") or {}

                        if index not in seen_calls:
                            seen_calls.add(index)

                            yield ToolCallStart(index=index, id=call.get("id") or None, name=function.get("name") or None)
                        elif call.get("id") or function.get("name"):
                            yield ToolCallDelta(index=index, id=call.get("id") or None, name=function.get("name") or None)

                        if function.get("arguments"):
                            yield ToolCallDelta(index=index, arguments=function["arguments"])

                    if choice.get("finish_reason"):
                        finish = _FINISH.get(str(choice["finish_reason"]), "other")
                        finished = True
        except OrqestraError as exc:
            if started and not isinstance(exc, StreamInterruptedError):
                raise StreamInterruptedError(
                    f"{self.name} stream ended early: {exc}",
                    partial_text="".join(text_so_far),
                    provider=self.name,
                    model=model,
                    retryable=getattr(exc, "retryable", None),
                ) from exc

            raise
        except Exception as exc:
            error = error_from_exception(exc, provider=self.name, model=model)

            if started:
                raise StreamInterruptedError(
                    f"{self.name} stream ended early: {error}", partial_text="".join(text_so_far), provider=self.name, model=model
                ) from exc

            raise error from exc

        if not started:
            raise InvalidResponseError(f"{self.name} sent an empty stream.", provider=self.name, model=model)

        if not finished:
            raise StreamInterruptedError(
                f"{self.name} stream ended before the answer was complete.",
                partial_text="".join(text_so_far),
                provider=self.name,
                model=model,
            )

        yield StreamEnd(finish_reason=finish, usage=usage)


# ============================================================================
# HELPERS
# ============================================================================


def _text_only(message: Message, what: str) -> str:
    parts = message.parts

    if not all(isinstance(part, TextPart) for part in parts):
        raise InvalidRequestError(f"A {what} message can only contain text through Chat Completions.")

    return "\n".join(part.text for part in parts if isinstance(part, TextPart))


def _text_parts(content: Any) -> list[TextPart]:
    if isinstance(content, str):
        return [TextPart(text=content)] if content else []

    if isinstance(content, list):
        return [
            TextPart(text=str(item["text"]))
            for item in content
            if isinstance(item, Mapping) and item.get("type") in ("text", "output_text") and item.get("text")
        ]

    return []


def _audio_format(media_type: str | None) -> str:
    return (media_type or "audio/wav").split("/")[-1].replace("mpeg", "mp3").replace("x-wav", "wav")
