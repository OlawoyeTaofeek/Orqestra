# src/orqestra/llm/providers/openai/responses_translate.py
"""Orqestra <-> OpenAI Responses API (``POST /v1/responses``): the request body and the complete response.

Nothing here touches the network, so every rule can be tested with plain dicts.

Rules worth knowing
-------------------
* The conversation is sent every time and nothing is stored on OpenAI's side (``store: false``), so a run can be
  replayed from your own trace. Set ``provider_options={"openai": {"store": True}}`` to let OpenAI keep it.
* ``system`` and ``developer`` messages become the top-level ``instructions``.
* A reasoning model's reasoning item comes back encrypted and must be sent with the next turn of a tool loop. It is
  kept as a ``ReasoningPart`` (``signature`` = the item id, ``data`` = the encrypted content, ``text`` = the summary)
  and rebuilt on the way out. Reasoning from another provider has no such id and is dropped.
* The ``id`` of message and function-call items is not sent back (the conversation is stateless); the call id is.
* Parameters the Responses API does not have (``stop``, ``seed``, penalties, ``top_k``) raise instead of being dropped.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from orqestra.core.blocks import (
    AudioPart,
    Citation,
    DocumentPart,
    ImagePart,
    ProviderPart,
    ReasoningPart,
    Refusal,
    TextPart,
    ToolCall,
    VideoPart,
)
from orqestra.core.errors import (
    InvalidRequestError,
    InvalidResponseError,
    UnsupportedFeatureError,
    UnsupportedMediaError,
    UnsupportedParameterError,
    error_from_response,
)
from orqestra.core.messages import (
    AIMessage,
    DeveloperMessage,
    HumanMessage,
    Message,
    SystemMessage,
    ToolMessage,
)
from orqestra.core.types import ChatRequest, ChatResponse, FinishReason
from orqestra.core.usage import Usage
from orqestra.core.types import ToolSpec
from orqestra.llm.pricing import with_hosted_calls

__all__ = [
    "build_request",
    "finish_from_response",
    "parse_response",
    "usage_from_openai",
]

_PROVIDER = "openai"
_OFF_LEVELS = frozenset({"off", "disabled"})
_DEFAULT_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

#: Request fields the Responses API does not have, and what to say about each.
_UNSUPPORTED = {
    "stop": "stop sequences",
    "seed": "seed",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
    "top_k": "top_k",
}


# ============================================================================
# REQUEST
# ============================================================================


def build_request(
    request: ChatRequest,
    *,
    model: str,
    name: str = _PROVIDER,
    efforts: Sequence[str] | None = None,
    reasoning_model: bool | None = None,
    stream: bool,
) -> dict[str, Any]:
    """Translate ``request`` into a Responses API body.

    Args:
        request: The neutral request.
        model: The model id to send.
        name: Provider name, for error messages.
        efforts: Reasoning levels this model takes (from the catalog); ``None`` accepts any known level.
        reasoning_model: Whether the model reasons (catalog); decides if encrypted reasoning is requested.
        stream: Whether to ask for a server-sent-event stream.

    Raises:
        UnsupportedParameterError: A parameter the Responses API or the model cannot honour.
        UnsupportedFeatureError: A regex constraint (OpenAI cannot do it).
        UnsupportedMediaError: A part OpenAI cannot read.
        InvalidRequestError: A message that cannot be expressed.
    """
    for field_name, label in _UNSUPPORTED.items():
        value = getattr(request, field_name)

        if value not in (None, ()):
            raise UnsupportedParameterError(
                f"The Responses API has no {label} parameter. Remove it (or use provider 'openai_chat' for Chat Completions).",
                parameter=field_name,
                provider=name,
                model=model,
            )

    instructions, items = _convert_messages(request.messages, name)
    body: dict[str, Any] = {"model": model, "input": items, "store": False}

    if instructions:
        body["instructions"] = instructions

    for key, value in (
        ("temperature", request.temperature),
        ("top_p", request.top_p),
        ("max_output_tokens", request.max_tokens),
        ("user", request.user),
    ):
        if value is not None:
            body[key] = value

    _apply_tools(request, body)
    _apply_response_format(request, body, model, name)
    _apply_reasoning(request, body, efforts, model, name)

    if reasoning_model and not _stores(request, name):
        body["include"] = ["reasoning.encrypted_content"]

    if stream:
        body["stream"] = True

    _merge_options(request.options_for(name), body)

    return body


def _stores(request: ChatRequest, name: str) -> bool:
    return bool(request.options_for(name).get("store"))


# ------------------------------------------------------------------- messages


def _convert_messages(
    messages: Sequence[Message], name: str
) -> tuple[str, list[dict[str, Any]]]:
    instructions: list[str] = []
    items: list[dict[str, Any]] = []

    for message in messages:
        if isinstance(message, (SystemMessage, DeveloperMessage)):
            for part in message.parts:
                if not isinstance(part, TextPart):
                    raise InvalidRequestError(
                        "A system message can only contain text.", provider=name
                    )

                if part.text.strip():
                    instructions.append(part.text)
        elif isinstance(message, HumanMessage):
            content = [_input_part(p, name) for p in message.parts if not _blank(p)]

            if content:
                items.append({"role": "user", "content": content})
        elif isinstance(message, AIMessage):
            items.extend(_assistant_items(message, name))
        elif isinstance(message, ToolMessage):
            items.append(_tool_output(message, name))
        else:  # pragma: no cover - the Message union is closed
            raise InvalidRequestError(
                f"Cannot send a {type(message).__name__} to OpenAI.", provider=name
            )

    return "\n\n".join(instructions), items


def _blank(part: Any) -> bool:
    return isinstance(part, TextPart) and not part.text.strip()


def _input_part(part: Any, name: str) -> dict[str, Any]:
    if isinstance(part, TextPart):
        return {"type": "input_text", "text": part.text}

    if isinstance(part, ImagePart):
        entry: dict[str, Any] = {"type": "input_image"}

        if part.source_type == "file_id":
            entry["file_id"] = part.data
        else:
            entry["image_url"] = part.to_url()

        if part.detail != "auto":
            entry["detail"] = part.detail

        return entry

    if isinstance(part, DocumentPart):
        if part.source_type == "text":
            return {"type": "input_text", "text": part.data}

        entry = {"type": "input_file"}

        if part.source_type == "file_id":
            entry["file_id"] = part.data
        elif part.source_type == "url":
            entry["file_url"] = part.data
        else:
            if not part.media_type:
                raise UnsupportedMediaError(
                    "A document sent as base64 needs a media_type.", provider=name
                )

            entry["file_data"] = f"data:{part.media_type};base64,{part.data}"
            entry["filename"] = part.filename or "document.pdf"

        return entry

    if isinstance(part, (AudioPart, VideoPart)):
        raise UnsupportedMediaError(
            f"The Responses API cannot read {part.type} input here. Use an audio-capable model through provider 'openai_chat'.",
            media_type=part.media_type or "",
            provider=name,
        )

    if isinstance(part, ProviderPart) and part.provider == _PROVIDER:
        return dict(part.data)

    raise InvalidRequestError(
        f"OpenAI cannot read '{part.type}' content in a user message.", provider=name
    )


def _assistant_items(message: AIMessage, name: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    text: list[str] = []

    def flush() -> None:
        if text:
            items.append(
                {
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "".join(text)}],
                }
            )
            text.clear()

    for part in message.parts:
        if isinstance(part, ReasoningPart):
            if part.signature and part.signature.startswith("rs_"):
                flush()
                item: dict[str, Any] = {
                    "type": "reasoning",
                    "id": part.signature,
                    "summary": [{"type": "summary_text", "text": part.text}]
                    if part.text
                    else [],
                }

                if part.data:
                    item["encrypted_content"] = part.data

                items.append(item)
        elif isinstance(part, TextPart):
            text.append(part.text)
        elif isinstance(part, ProviderPart):
            if part.provider == _PROVIDER:
                flush()
                items.append(dict(part.data))
        else:
            raise InvalidRequestError(
                f"OpenAI cannot take '{part.type}' content in an assistant message.",
                provider=name,
            )

    flush()

    for call in message.tool_calls:
        items.append(
            {
                "type": "function_call",
                "call_id": call.id,
                "name": call.name,
                "arguments": call.arguments_json(),
            }
        )

    return items


def _tool_output(message: ToolMessage, name: str) -> dict[str, Any]:
    parts = [
        p for p in message.parts if not _blank(p) and not isinstance(p, ProviderPart)
    ]
    output: str | list[dict[str, Any]]

    if all(isinstance(p, TextPart) for p in parts):
        output = "\n".join(p.text for p in parts if isinstance(p, TextPart))
    else:
        output = [_input_part(p, name) for p in parts]

    return {
        "type": "function_call_output",
        "call_id": message.tool_call_id,
        "output": output,
    }


# ------------------------------------------------------------------- parameters


def _hosted_tool(tool: ToolSpec, body: dict[str, Any]) -> dict[str, Any]:
    """An ``oq.hosted`` tool as OpenAI's own (Responses API, checked 2026-12-18)."""
    kind = tool.provider_data["hosted"]
    options: dict[str, Any] = dict(tool.provider_data.get("options") or {})

    if kind == "web_search":
        entry: dict[str, Any] = {"type": "web_search"}

        if options.get("allowed_domains"):
            entry["filters"] = {"allowed_domains": options["allowed_domains"]}

        if options.get("country") or options.get("city"):
            entry["user_location"] = {"type": "approximate", **{k: options[k] for k in ("country", "city") if options.get(k)}}

        if options.get("max_uses"):
            body["max_tool_calls"] = options["max_uses"]

        return entry

    if kind == "code_execution":
        return {"type": "code_interpreter", "container": {"type": "auto"}}

    if kind == "file_search":
        return {"type": "file_search", **options}

    raise UnsupportedFeatureError(f"OpenAI has no hosted {kind}.", features=[f"hosted_{kind}"], provider=_PROVIDER)


def _apply_tools(request: ChatRequest, body: dict[str, Any]) -> None:
    if not request.tools:
        return

    body["tools"] = [
        _hosted_tool(tool, body)
        if tool.type == "builtin" and "hosted" in tool.provider_data
        else {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
            "strict": bool(
                tool.strict
            ),  # the API tries strict mode when this is left out; keep the schema as given
        }
        for tool in request.tools
    ]
    choice = request.tool_choice

    if choice.mode == "tool":
        body["tool_choice"] = {"type": "function", "name": choice.name}
    else:
        body["tool_choice"] = choice.mode

    if request.parallel_tool_calls is not None:
        body["parallel_tool_calls"] = request.parallel_tool_calls


def _apply_response_format(
    request: ChatRequest, body: dict[str, Any], model: str, name: str
) -> None:
    fmt = request.response_format

    if fmt.type == "regex":
        raise UnsupportedFeatureError(
            "OpenAI cannot constrain output with a regex. Use a json schema (an enum for a fixed set of answers), or Together.",
            features=["regex_output"],
            provider=name,
            model=model,
        )

    if fmt.type == "json_object":
        body.setdefault("text", {})["format"] = {"type": "json_object"}
    elif fmt.type == "json_schema":
        schema: dict[str, Any] = {
            "type": "json_schema",
            "name": fmt.name,
            "schema": fmt.provider_schema(),
            "strict": fmt.strict,
        }

        if fmt.description:
            schema["description"] = fmt.description

        body.setdefault("text", {})["format"] = schema


def _apply_reasoning(
    request: ChatRequest,
    body: dict[str, Any],
    efforts: Sequence[str] | None,
    model: str,
    name: str,
) -> None:
    reasoning = request.reasoning

    if reasoning.is_empty:
        return

    if reasoning.budget_tokens is not None:
        raise UnsupportedParameterError(
            "OpenAI reasoning takes a level, not a token budget. Use reasoning='low' (or medium, high ...). "
            "Cap the cost with max_tokens.",
            parameter="reasoning.budget_tokens",
            provider=name,
            model=model,
        )

    accepted = tuple(efforts) if efforts else _DEFAULT_EFFORTS
    config: dict[str, Any] = {}
    effort = reasoning.effort

    if effort in _OFF_LEVELS:
        effort = "none"

    if effort is not None:
        reasoning.model_copy(update={"effort": effort}).require_effort(
            accepted, provider=name, model=model
        )
        config["effort"] = effort

    if reasoning.summary is not None:
        config["summary"] = reasoning.summary
    elif reasoning.include_thoughts:
        config["summary"] = "auto"

    if config:
        body["reasoning"] = config


def _merge_options(options: Mapping[str, Any], body: dict[str, Any]) -> None:
    """``provider_options['openai']`` goes into the body as-is (dicts merge; ``tools`` are added to ours).

    Use it for OpenAI-only features: ``{"tools": [{"type": "web_search"}]}``, ``{"text": {"verbosity": "low"}}``,
    ``{"store": True}``, ``{"prompt_cache_key": "..."}``, ``{"service_tier": "flex"}`` ...
    """
    extra = dict(options)
    tools = extra.pop("tools", None)

    if tools:
        body.setdefault("tools", []).extend(tools)

    _deep_update(body, extra)


def _deep_update(target: dict[str, Any], extra: Mapping[str, Any]) -> None:
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value


# ============================================================================
# RESPONSE
# ============================================================================


def count_searches(data: Mapping[str, Any]) -> int:
    """How many hosted web searches a response made (its ``web_search_call`` output items)."""
    output = data.get("output")

    return sum(1 for item in output if isinstance(item, Mapping) and item.get("type") == "web_search_call") if isinstance(output, list) else 0


def usage_from_openai(raw: Mapping[str, Any] | None) -> Usage:
    """Orqestra ``Usage`` from a Responses ``usage`` object (cached and reasoning tokens split out)."""
    return Usage.from_provider(raw, provider=_PROVIDER)


def finish_from_response(
    status: str | None,
    incomplete_reason: str | None,
    *,
    has_tool_calls: bool,
    refused: bool,
) -> FinishReason:
    """Orqestra finish reason from a response's ``status`` and ``incomplete_details.reason``."""
    if status == "incomplete":
        if incomplete_reason == "content_filter":
            return "content_filter"

        return "length" if incomplete_reason in (None, "max_output_tokens") else "other"

    if status == "failed":
        return "error"

    if refused:
        return "refusal"

    return "tool_calls" if has_tool_calls else "stop"


def citation_from(annotation: Mapping[str, Any]) -> Citation | None:
    """A citation from an ``output_text`` annotation (web search ``url_citation``, file citation ...)."""
    kind = annotation.get("type")

    if kind == "url_citation":
        return Citation(
            title=annotation.get("title"),
            url=annotation.get("url"),
            start_index=annotation.get("start_index"),
            end_index=annotation.get("end_index"),
            provider_data=dict(annotation),
        )

    if kind in ("file_citation", "container_file_citation"):
        return Citation(
            title=annotation.get("filename"),
            start_index=annotation.get("index") or annotation.get("start_index"),
            end_index=annotation.get("end_index"),
            provider_data=dict(annotation),
        )

    return None


def reasoning_part(item: Mapping[str, Any]) -> ReasoningPart:
    """The ``ReasoningPart`` for a ``reasoning`` output item."""
    summary = item.get("summary") or []
    text = "\n\n".join(
        str(s.get("text") or "")
        for s in summary
        if isinstance(s, Mapping) and s.get("text")
    )

    return ReasoningPart(
        text=text or None,
        signature=str(item["id"]) if item.get("id") else None,
        data=item.get("encrypted_content") or None,
    )


def parse_response(
    data: Mapping[str, Any],
    request: ChatRequest,
    headers: Mapping[str, str],
    *,
    name: str = _PROVIDER,
) -> ChatResponse:
    """Build the ``ChatResponse`` from a complete Responses API reply.

    Raises:
        ProviderError: The response reports ``status: failed``.
        InvalidResponseError: The reply has no ``output``.
    """
    model = request.model or ""
    error = data.get("error")

    if data.get("status") == "failed" or (
        isinstance(error, Mapping) and error.get("message")
    ):
        info = error if isinstance(error, Mapping) else {}

        raise error_from_response(
            str(info.get("message") or "The response failed."),
            code=str(info["code"]) if info.get("code") else None,
            provider=name,
            model=model,
            request_id=data.get("id"),
        )

    output = data.get("output")

    if not isinstance(output, list):
        raise InvalidResponseError(
            f"{name} returned no output.", provider=name, model=model
        )

    content: list[Any] = []
    calls: list[ToolCall] = []
    refusal: Refusal | None = None

    for item in output:
        if not isinstance(item, Mapping):
            continue

        kind = item.get("type")

        if kind == "message":
            for block in item.get("content") or []:
                if not isinstance(block, Mapping):
                    continue

                if block.get("type") == "output_text":
                    citations = [
                        c
                        for a in block.get("annotations") or []
                        if isinstance(a, Mapping)
                        and (c := citation_from(a)) is not None
                    ]
                    text = str(block.get("text") or "")

                    if text or citations:
                        content.append(TextPart(text=text, citations=citations))
                elif block.get("type") == "refusal":
                    refusal = Refusal(
                        reason=str(
                            block.get("refusal") or "The model declined to answer."
                        )
                    )
        elif kind == "function_call":
            calls.append(
                ToolCall.from_arguments(
                    str(item.get("name") or "unknown"),
                    item.get("arguments"),
                    id=item.get("call_id") or None,
                )
            )
        elif kind == "reasoning":
            content.append(reasoning_part(item))
        elif isinstance(
            kind, str
        ):  # hosted tools (web search, code interpreter ...): kept so the next turn can echo them
            content.append(ProviderPart(provider=_PROVIDER, kind=kind, data=dict(item)))

    details = data.get("incomplete_details")
    reason = details.get("reason") if isinstance(details, Mapping) else None
    status = data.get("status")
    finish = finish_from_response(
        status if isinstance(status, str) else None,
        reason if isinstance(reason, str) else None,
        has_tool_calls=bool(calls),
        refused=refusal is not None and not calls,
    )
    lowered = {k.lower(): v for k, v in headers.items()}
    extra = {
        k: data[k]
        for k in ("status", "incomplete_details", "service_tier")
        if data.get(k) is not None
    }

    return ChatResponse(
        id=data.get("id"),
        request_id=request.request_id,
        provider_request_id=lowered.get("x-request-id"),
        model=str(data.get("model") or model),
        provider=name,
        message=AIMessage(content, tool_calls=calls, refusal=refusal),
        finish_reason=finish,
        usage=with_hosted_calls(usage_from_openai(data.get("usage")), "openai", "web_search", count_searches(data)),
        provider_data=extra,
    )
