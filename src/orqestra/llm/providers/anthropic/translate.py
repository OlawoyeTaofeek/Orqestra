# src/orqestra/llm/providers/anthropic/translate.py
"""Orqestra <-> Anthropic Messages API: the request body and the complete response.

Nothing here touches the network, so every rule can be tested with plain dicts.

Rules worth knowing
-------------------
* ``system`` and ``developer`` messages become the top-level ``system`` field (Anthropic has no system role).
* A ``ToolMessage`` becomes a ``tool_result`` block inside a *user* message; consecutive tool messages share one.
* Thinking blocks are echoed back exactly as received (signature included). Reasoning that came from another
  provider has no Anthropic signature and is dropped, because Anthropic would reject it.
* Parameters the model cannot honour raise ``UnsupportedParameterError`` instead of being dropped.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from orqestra.core.blocks import (
    AudioPart,
    CacheControl,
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
from orqestra.llm.providers.anthropic import config
from orqestra.core.types import ToolSpec
from orqestra.llm.pricing import with_hosted_calls

__all__ = [
    "Wire",
    "build_request",
    "parse_message",
    "stop_reason_to_finish",
    "usage_from_anthropic",
]

_ID_UNSAFE = re.compile(r"[^a-zA-Z0-9_-]")
_PROVIDER = config.NAME

_FINISH: dict[str, FinishReason] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "pause_turn": "pause",
    "refusal": "refusal",
}


@dataclass
class Wire:
    """A request ready to send: the JSON body and the beta features it needs (sent as ``anthropic-beta``)."""

    body: dict[str, Any]
    betas: set[str] = field(default_factory=set)

    @property
    def headers(self) -> dict[str, str]:
        return {"anthropic-beta": ",".join(sorted(self.betas))} if self.betas else {}


# ============================================================================
# REQUEST
# ============================================================================


def build_request(
    request: ChatRequest,
    *,
    model: str,
    name: str = _PROVIDER,
    max_output: int | None = None,
    stream: bool,
) -> Wire:
    """Translate ``request`` into a Messages API body.

    Args:
        request: The neutral request.
        model: The model id to send.
        name: Provider name, for error messages.
        max_output: The model's output limit from the catalog (caps the default ``max_tokens``).
        stream: Whether to ask for a server-sent-event stream.

    Raises:
        UnsupportedParameterError: A parameter the model cannot honour.
        UnsupportedMediaError: A part Anthropic cannot read.
        InvalidRequestError: A message that cannot be expressed.
    """
    traits = config.traits_for(model)
    wire = Wire(body={"model": model})  # pyright: ignore
    body = wire.body
    system, messages = _convert_messages(request.messages, wire, name)

    max_tokens = _max_tokens(request, max_output)
    body["max_tokens"] = max_tokens
    body["messages"] = messages

    if system:
        body["system"] = system

    _apply_sampling(request, body, traits, model, name)

    if request.stop:
        body["stop_sequences"] = list(request.stop)

    for field_name in ("seed", "presence_penalty", "frequency_penalty"):
        if getattr(request, field_name) is not None:
            raise UnsupportedParameterError(
                f"Anthropic has no '{field_name}' parameter. Remove it.",
                parameter=field_name,
                provider=name,
                model=model,
            )

    if request.user:
        body["metadata"] = {"user_id": request.user}

    _apply_tools(request, body, traits, model, name)

    if "tools" not in body:
        _tool_history_as_text(messages)

    _apply_response_format(request, body, model, name)
    _apply_reasoning(request, body, traits, model, name, max_tokens)

    if stream:
        body["stream"] = True

    _merge_options(request.options_for(_PROVIDER), wire)

    return wire


def _max_tokens(request: ChatRequest, max_output: int | None) -> int:
    if request.max_tokens is not None:
        return request.max_tokens

    wanted = config.DEFAULT_MAX_TOKENS
    budget = request.reasoning.budget_tokens

    if budget:
        wanted = max(
            wanted, budget + 8192
        )  # manual thinking needs room above its budget

    return min(wanted, max_output) if max_output else wanted


# ------------------------------------------------------------------- messages


def _convert_messages(
    messages: Sequence[Message], wire: Wire, name: str
) -> tuple[str | list[dict[str, Any]] | None, list[dict[str, Any]]]:
    system_blocks: list[dict[str, Any]] = []
    out: list[dict[str, Any]] = []

    def push(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return

        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for message in messages:
        if isinstance(message, (SystemMessage, DeveloperMessage)):
            for part in message.parts:
                if not isinstance(part, TextPart):
                    raise InvalidRequestError(
                        "A system message can only contain text.", provider=name
                    )

                if part.text.strip():
                    system_blocks.append(
                        _with_cache({"type": "text", "text": part.text}, part)
                    )
        elif isinstance(message, HumanMessage):
            push(
                "user",
                [
                    _user_block(part, wire, name)
                    for part in message.parts
                    if not _blank(part)
                ],
            )
        elif isinstance(message, AIMessage):
            push("assistant", _assistant_blocks(message, name))
        elif isinstance(message, ToolMessage):
            push("user", [_tool_result(message, wire, name)])
        else:  # pragma: no cover - the Message union is closed
            raise InvalidRequestError(
                f"Cannot send a {type(message).__name__} to Anthropic.", provider=name
            )

    _tool_results_first(out)

    return _system_field(system_blocks), out


def _tool_history_as_text(messages: list[dict[str, Any]]) -> None:
    """Rewrite earlier tool calls and results as text, for a request that offers no tools.

    Anthropic refuses ``tool_use`` and ``tool_result`` blocks in a request without ``tools``. That happens when a
    conversation that used tools continues with a model that has none (an agent handing over to one without tools).
    The model still reads what was called and what came back.
    """
    names: dict[str, str] = {}

    for message in messages:
        blocks: list[dict[str, Any]] = []

        for block in message["content"]:
            kind = block.get("type")

            if kind == "tool_use":
                names[block["id"]] = block["name"]
                arguments = json.dumps(block.get("input") or {}, ensure_ascii=False)
                blocks.append({"type": "text", "text": f"[called the tool {block['name']} with {arguments}]"})
            elif kind == "tool_result":
                tool = names.get(block["tool_use_id"], "a tool")
                label = "error from" if block.get("is_error") else "result of"
                content = block.get("content")

                if isinstance(content, str):
                    blocks.append({"type": "text", "text": f"[{label} {tool}: {content}]"})
                else:
                    blocks.append({"type": "text", "text": f"[{label} {tool}:]"})
                    blocks.extend(content or [])
            else:
                blocks.append(block)

        message["content"] = blocks


def _blank(part: Any) -> bool:
    return isinstance(part, TextPart) and not part.text.strip()


def _system_field(blocks: list[dict[str, Any]]) -> str | list[dict[str, Any]] | None:
    if not blocks:
        return None

    if any("cache_control" in block for block in blocks):
        return blocks

    return "\n\n".join(block["text"] for block in blocks)


def _tool_results_first(messages: list[dict[str, Any]]) -> None:
    """Anthropic requires the ``tool_result`` blocks to open the user message that answers a tool call."""
    for message in messages:
        if message["role"] == "user":
            blocks = message["content"]
            message["content"] = [b for b in blocks if b["type"] == "tool_result"] + [
                b for b in blocks if b["type"] != "tool_result"
            ]


def safe_id(value: str) -> str:
    """A tool-call id Anthropic accepts (letters, digits, ``_`` and ``-``); the same input always gives the same output."""
    return _ID_UNSAFE.sub("_", value)[:64] or "call"


def _cache(control: CacheControl | None) -> dict[str, str] | None:
    if control is None or control.type != "ephemeral":
        return None

    found = {"type": "ephemeral"}

    if control.ttl in ("5m", "1h"):
        found["ttl"] = control.ttl

    return found


def _with_cache(block: dict[str, Any], part: Any) -> dict[str, Any]:
    cache = _cache(getattr(part, "cache_control", None))

    if cache:
        block["cache_control"] = cache

    return block


def _user_block(part: Any, wire: Wire, name: str) -> dict[str, Any]:
    if isinstance(part, TextPart):
        return _with_cache({"type": "text", "text": part.text}, part)

    if isinstance(part, ImagePart):
        return _with_cache(
            {"type": "image", "source": _image_source(part, wire, name)}, part
        )

    if isinstance(part, DocumentPart):
        return _with_cache(_document(part, wire, name), part)

    if isinstance(part, (AudioPart, VideoPart)):
        raise UnsupportedMediaError(
            f"Anthropic cannot read {part.type} input.",
            media_type=part.media_type or "",
            provider=name,
        )

    if isinstance(part, ProviderPart) and part.provider == _PROVIDER:
        return dict(part.data)

    raise InvalidRequestError(
        f"Anthropic cannot read '{part.type}' content in a user message.", provider=name
    )


def _image_source(part: ImagePart, wire: Wire, name: str) -> dict[str, Any]:
    if part.source_type == "url":
        return {"type": "url", "url": part.data}

    if part.source_type == "file_id":
        wire.betas.add(config.BETA_FILES)

        return {"type": "file", "file_id": part.data}

    if not part.media_type:
        raise UnsupportedMediaError(
            "An image sent as base64 needs a media_type (image/png, image/jpeg ...).",
            provider=name,
        )

    return {"type": "base64", "media_type": part.media_type, "data": part.data}


def _document(part: DocumentPart, wire: Wire, name: str) -> dict[str, Any]:
    if part.source_type == "text":
        source: dict[str, Any] = {
            "type": "text",
            "media_type": "text/plain",
            "data": part.data,
        }
    elif part.source_type == "url":
        source = {"type": "url", "url": part.data}
    elif part.source_type == "file_id":
        wire.betas.add(config.BETA_FILES)
        source = {"type": "file", "file_id": part.data}
    else:
        if part.media_type not in ("application/pdf", "text/plain"):
            raise UnsupportedMediaError(
                f"Anthropic reads PDF and plain-text documents; got {part.media_type!r}.",
                media_type=part.media_type or "",
                provider=name,
            )

        source = {"type": "base64", "media_type": part.media_type, "data": part.data}

    block: dict[str, Any] = {"type": "document", "source": source}

    if part.title or part.filename:
        block["title"] = part.title or part.filename

    if part.enable_citations:
        block["citations"] = {"enabled": True}

    return block


def _assistant_blocks(message: AIMessage, name: str) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []

    for part in message.parts:
        if isinstance(part, ReasoningPart):
            if part.redacted and part.data:
                blocks.append({"type": "redacted_thinking", "data": part.data})
            elif part.signature:  # reasoning without Anthropic's signature (another provider's) cannot be sent back
                blocks.append(
                    {
                        "type": "thinking",
                        "thinking": part.text or "",
                        "signature": part.signature,
                    }
                )
        elif isinstance(part, TextPart):
            if part.text.strip():
                blocks.append(_with_cache({"type": "text", "text": part.text}, part))
        elif isinstance(part, ProviderPart):
            if part.provider == _PROVIDER:
                blocks.append(dict(part.data))
        else:
            raise InvalidRequestError(
                f"Anthropic cannot take '{part.type}' content in an assistant message.",
                provider=name,
            )

    for call in message.tool_calls:
        blocks.append(
            {
                "type": "tool_use",
                "id": safe_id(call.id),
                "name": call.name,
                "input": dict(call.arguments),
            }
        )

    return blocks


def _tool_result(message: ToolMessage, wire: Wire, name: str) -> dict[str, Any]:
    parts = [p for p in message.parts if not _blank(p)]
    content: str | list[dict[str, Any]]

    if all(isinstance(p, TextPart) for p in parts):
        content = "\n".join(p.text for p in parts if isinstance(p, TextPart))
    else:
        content = []

        for part in parts:
            if isinstance(part, ProviderPart):
                continue

            content.append(_user_block(part, wire, name))

    block: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": safe_id(message.tool_call_id),
        "content": content,
    }

    if message.is_error:
        block["is_error"] = True

    return block


# ------------------------------------------------------------------- parameters


def _apply_sampling(
    request: ChatRequest,
    body: dict[str, Any],
    traits: config.ModelTraits | None,
    model: str,
    name: str,
) -> None:
    given = {
        k: v
        for k, v in (
            ("temperature", request.temperature),
            ("top_p", request.top_p),
            ("top_k", request.top_k),
        )
        if v is not None
    }

    if not given:
        return

    if traits is not None and not traits.sampling:
        raise UnsupportedParameterError(
            f"{model} rejects temperature, top_p and top_k (the API answers 400 to any non-default value). Remove {', '.join(given)}.",
            parameter=next(iter(given)),
            provider=name,
            model=model,
        )

    if request.temperature is not None and request.temperature > 1:
        raise UnsupportedParameterError(
            "Anthropic temperature ranges from 0 to 1.",
            parameter="temperature",
            provider=name,
            model=model,
        )

    if (
        request.temperature is not None
        and request.top_p is not None
        and traits is not None
    ):
        raise UnsupportedParameterError(
            f"{model} accepts temperature or top_p, not both.",
            parameter="top_p",
            provider=name,
            model=model,
        )

    body.update(given)


def _hosted_tool(tool: ToolSpec, model: str, name: str) -> dict[str, Any]:
    """An ``oq.hosted`` tool as Anthropic's own server tool (checked 2026-12-18; no beta header needed)."""
    kind = tool.provider_data["hosted"]
    options: dict[str, Any] = dict(tool.provider_data.get("options") or {})

    if kind == "web_search":
        entry: dict[str, Any] = {"type": "web_search_20250305", "name": "web_search", "max_uses": options.get("max_uses", 5)}

        if options.get("allowed_domains"):
            entry["allowed_domains"] = options["allowed_domains"]

        if options.get("country") or options.get("city"):
            entry["user_location"] = {"type": "approximate", **{k: options[k] for k in ("country", "city") if options.get(k)}}

        return entry

    if kind == "code_execution":
        return {"type": "code_execution_20250825", "name": "code_execution"}

    raise UnsupportedFeatureError(f"Anthropic has no hosted {kind}.", features=[f"hosted_{kind}"], provider=name, model=model)


def _apply_tools(
    request: ChatRequest,
    body: dict[str, Any],
    traits: config.ModelTraits | None,
    model: str,
    name: str,
) -> None:
    if not request.tools:
        return

    tools: list[dict[str, Any]] = []

    for tool in request.tools:
        if tool.type == "builtin" and "hosted" in tool.provider_data:
            tools.append(_hosted_tool(tool, model, name))
            continue

        entry: dict[str, Any] = {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.parameters,
        }

        if tool.strict:
            entry["strict"] = True

        tools.append(entry)

    body["tools"] = tools
    choice = request.tool_choice
    forced = choice.mode in ("required", "tool")

    if forced and traits is not None and not traits.forced_tools:
        raise UnsupportedParameterError(
            f"{model} rejects a forced tool_choice on every request. Use tool_choice='auto' and say in the prompt which tool to use "
            "(or use a strict tool / json_schema response_format).",
            parameter="tool_choice",
            provider=name,
            model=model,
        )

    wire_choice: dict[str, Any] | None = None

    if choice.mode == "none":
        wire_choice = {"type": "none"}
    elif choice.mode == "required":
        wire_choice = {"type": "any"}
    elif choice.mode == "tool":
        wire_choice = {"type": "tool", "name": choice.name}
    elif request.parallel_tool_calls is False:
        wire_choice = {"type": "auto"}

    if wire_choice is not None:
        if request.parallel_tool_calls is False and wire_choice["type"] != "none":
            wire_choice["disable_parallel_tool_use"] = True

        body["tool_choice"] = wire_choice


def _apply_response_format(
    request: ChatRequest, body: dict[str, Any], model: str, name: str
) -> None:
    fmt = request.response_format

    if fmt.type == "json_object":
        raise UnsupportedParameterError(
            "Anthropic has no free-form JSON mode. Use response_format=<a Pydantic class or JSON schema> instead.",
            parameter="response_format",
            provider=name,
            model=model,
        )

    if fmt.type == "regex":
        raise UnsupportedFeatureError(
            "Anthropic cannot constrain output with a regex. Use a json schema (an enum for a fixed set of answers).",
            features=["regex_output"],
            provider=name,
            model=model,
        )

    if fmt.type == "json_schema":
        body.setdefault("output_config", {})["format"] = {
            "type": "json_schema",
            "schema": fmt.provider_schema(),
        }


def _apply_reasoning(
    request: ChatRequest,
    body: dict[str, Any],
    traits: config.ModelTraits | None,
    model: str,
    name: str,
    max_tokens: int,
) -> None:
    reasoning = request.reasoning

    if reasoning.is_empty:
        return

    def refuse(message: str, parameter: str) -> UnsupportedParameterError:
        return UnsupportedParameterError(
            message, parameter=parameter, provider=name, model=model
        )

    modes = traits.thinking if traits is not None else None
    thinking: dict[str, Any]

    if reasoning.effort in config.OFF_LEVELS:
        if reasoning.budget_tokens:
            raise refuse(
                "reasoning cannot be both off and have budget_tokens.",
                "reasoning.budget_tokens",
            )

        if modes is None or "disabled" in modes:
            body["thinking"] = {"type": "disabled"}
        elif "between_tools" in modes:
            body["thinking"] = {
                "type": "between_tools"
            }  # the closest 'off' this model has
        else:
            raise refuse(
                f"{model} cannot turn thinking off (it always thinks). Lower the cost with reasoning='low' instead.",
                "reasoning.effort",
            )

        return

    if reasoning.budget_tokens is not None:
        if modes is not None and "enabled" not in modes:
            raise refuse(
                f"{model} does not take budget_tokens (manual thinking). Use reasoning='high' (or low/medium/xhigh/max) instead.",
                "reasoning.budget_tokens",
            )

        if reasoning.budget_tokens < 1024:
            raise refuse(
                "budget_tokens must be at least 1024.", "reasoning.budget_tokens"
            )

        if reasoning.budget_tokens >= max_tokens:
            raise refuse(
                f"budget_tokens ({reasoning.budget_tokens}) must be below max_tokens ({max_tokens}); thinking counts against max_tokens.",
                "reasoning.budget_tokens",
            )

        thinking = {"type": "enabled", "budget_tokens": reasoning.budget_tokens}
    else:
        if modes is not None and "adaptive" not in modes:
            raise refuse(
                f"{model} has no adaptive thinking. Set reasoning=<budget_tokens> (at least 1024) instead.",
                "reasoning.effort",
            )

        thinking = {"type": "adaptive"}

    if reasoning.include_thoughts is False:
        thinking["display"] = "omitted"
    elif reasoning.include_thoughts or reasoning.summary is not None:
        thinking["display"] = "summarized"

    body["thinking"] = thinking

    if reasoning.effort is not None:
        if traits is not None:
            if not traits.efforts:
                raise refuse(
                    f"{model} does not take an effort level. Use reasoning=<budget_tokens> instead.",
                    "reasoning.effort",
                )

            reasoning.require_effort(traits.efforts, provider=name, model=model)

        body.setdefault("output_config", {})["effort"] = reasoning.effort


def _merge_options(options: Mapping[str, Any], wire: Wire) -> None:
    """``provider_options['anthropic']`` goes into the body as-is (dicts merge); ``betas`` become the beta header."""
    extra = dict(options)
    betas = extra.pop("betas", None)

    if betas:
        wire.betas.update([betas] if isinstance(betas, str) else betas)

    _deep_update(wire.body, extra)


def _deep_update(target: dict[str, Any], extra: Mapping[str, Any]) -> None:
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value


# ============================================================================
# RESPONSE
# ============================================================================


def usage_from_anthropic(raw: Mapping[str, Any] | None) -> Usage:
    """Orqestra ``Usage`` from an Anthropic usage object (cache reads and writes counted, thinking tokens split out,
    hosted web searches counted from ``server_tool_use``)."""
    usage = Usage.from_provider(raw, provider=_PROVIDER)
    server = (raw or {}).get("server_tool_use")
    searches = server.get("web_search_requests") if isinstance(server, Mapping) else None

    return with_hosted_calls(usage, "anthropic", "web_search", searches) if isinstance(searches, int) else usage


def stop_reason_to_finish(
    reason: str | None, *, has_tool_calls: bool = False
) -> FinishReason:
    if reason is None:
        return "tool_calls" if has_tool_calls else "stop"

    return _FINISH.get(reason, "other")


def citation_from(raw: Mapping[str, Any]) -> Citation:
    start = raw.get(
        "start_char_index", raw.get("start_page_number", raw.get("start_block_index"))
    )
    end = raw.get(
        "end_char_index", raw.get("end_page_number", raw.get("end_block_index"))
    )

    return Citation(
        title=raw.get("document_title") or raw.get("title"),
        url=raw.get("url"),
        cited_text=raw.get("cited_text"),
        start_index=start if isinstance(start, int) else None,
        end_index=end if isinstance(end, int) else None,
        provider_data=dict(raw),
    )


def parse_message(
    data: Mapping[str, Any],
    request: ChatRequest,
    headers: Mapping[str, str],
    *,
    name: str = _PROVIDER,
) -> ChatResponse:
    """Build the ``ChatResponse`` from a complete Messages API reply."""
    model = request.model or ""
    raw_content = data.get("content")

    if not isinstance(raw_content, list):
        raise InvalidResponseError(
            f"{name} returned no content.", provider=name, model=model
        )

    content: list[Any] = []
    calls: list[ToolCall] = []

    for block in raw_content:
        if not isinstance(block, Mapping):
            continue

        kind = block.get("type")

        if kind == "text":
            text = str(block.get("text") or "")
            citations = [
                citation_from(c)
                for c in block.get("citations") or []
                if isinstance(c, Mapping)
            ]

            if text or citations:
                content.append(TextPart(text=text, citations=citations))
        elif kind == "thinking":
            content.append(
                ReasoningPart(
                    text=str(block.get("thinking") or ""),
                    signature=block.get("signature") or None,
                )
            )
        elif kind == "redacted_thinking":
            content.append(
                ReasoningPart(
                    redacted=True, data=str(block.get("data") or ""), text=None
                )
            )
        elif kind == "tool_use":
            arguments = block.get("input")
            calls.append(
                ToolCall.from_arguments(
                    str(block.get("name") or "unknown"),
                    arguments if isinstance(arguments, Mapping) else {},
                    id=block.get("id"),
                )
            )
        elif isinstance(
            kind, str
        ):  # server tools (web search ...), kept so the next turn can echo them back
            content.append(
                ProviderPart(provider=_PROVIDER, kind=kind, data=dict(block))
            )

    stop_reason = data.get("stop_reason")
    finish = stop_reason_to_finish(
        stop_reason if isinstance(stop_reason, str) else None,
        has_tool_calls=bool(calls),
    )
    refusal = None

    if finish == "refusal":
        said = "".join(p.text for p in content if isinstance(p, TextPart))
        refusal = Refusal(
            reason=said or "The model declined to answer.",  # pyright: ignore
            provider_data=dict(data.get("stop_details") or {}),
        )

    lowered = {k.lower(): v for k, v in headers.items()}
    extra = {
        k: data[k]
        for k in ("stop_reason", "stop_sequence", "stop_details", "container")
        if data.get(k) is not None
    }

    return ChatResponse(
        id=data.get("id"),
        request_id=request.request_id,
        provider_request_id=lowered.get("request-id"),
        model=str(data.get("model") or model),
        provider=name,
        message=AIMessage(content, tool_calls=calls, refusal=refusal),
        finish_reason=finish,
        usage=usage_from_anthropic(data.get("usage")),
        provider_data=extra,
    )