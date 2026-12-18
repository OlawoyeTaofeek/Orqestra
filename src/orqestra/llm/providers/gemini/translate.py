# src/orqestra/llm/providers/gemini/translate.py
"""Orqestra <-> Gemini ``generateContent``: the request body and the complete response.

Nothing here touches the network, so every rule can be tested with plain dicts.

Rules worth knowing
-------------------
* ``system`` and ``developer`` messages become ``systemInstruction`` (Gemini has no system role).
* Roles are ``user`` and ``model``. A ``ToolMessage`` becomes a ``functionResponse`` part in a *user* turn;
  consecutive tool messages share one turn (parallel calls).
* Thought signatures: Gemini attaches an encrypted ``thoughtSignature`` to a part and requires it back on
  function calls. It is kept as a signature-only ``ReasoningPart`` and re-attached to its own part on the
  next turn (see ``_attach_signatures``). A function call that arrived from another provider has no signature.
* Parameters the model cannot honour raise ``UnsupportedParameterError`` instead of being dropped.
"""

from __future__ import annotations

import json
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
from orqestra.llm.providers.gemini import config
from orqestra.llm.pricing import with_hosted_calls

__all__ = [
    "build_request",
    "finish_from_gemini",
    "parse_response",
    "usage_from_gemini",
]

_PROVIDER = config.NAME

#: Part keys that are content we do not model natively; kept as ``ProviderPart`` so they survive a round trip.
_PASSTHROUGH_KEYS = (
    "executableCode",
    "codeExecutionResult",
    "inlineData",
    "fileData",
    "toolCall",
    "toolResponse",
)

_HOSTED = {"web_search": "google_search", "code_execution": "code_execution"}  # generateContent tool fields

_FINISH: dict[str, FinishReason] = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
    "IMAGE_SAFETY": "content_filter",
    "LANGUAGE": "refusal",
    "MALFORMED_FUNCTION_CALL": "error",
    "UNEXPECTED_TOOL_CALL": "error",
    "TOO_MANY_TOOL_CALLS": "error",
    "OTHER": "other",
}


# ============================================================================
# REQUEST
# ============================================================================


def build_request(
    request: ChatRequest, *, model: str, name: str = _PROVIDER
) -> dict[str, Any]:
    """Translate ``request`` into a ``generateContent`` body (the model goes in the URL, not the body).

    Raises:
        UnsupportedParameterError: A parameter the model cannot honour.
        UnsupportedMediaError: A part Gemini cannot read.
        InvalidRequestError: A message that cannot be expressed.
    """
    traits = config.traits_for(model)
    system, contents = _convert_messages(request.messages, name)
    body: dict[str, Any] = {"contents": contents}

    if system:
        body["systemInstruction"] = {"parts": [{"text": text} for text in system]}

    generation = _generation_config(request, traits, model, name)

    _apply_tools(request, body, model, name)
    _apply_response_format(request, generation, model, name)
    _apply_reasoning(request, generation, traits, model, name)

    if generation:
        body["generationConfig"] = generation

    if request.user:
        raise UnsupportedParameterError(
            "The Gemini API has no 'user' field. Remove it.",
            parameter="user",
            provider=name,
            model=model,
        )

    _merge_options(request.options_for(_PROVIDER), body)

    return body


# ------------------------------------------------------------------- messages


def _convert_messages(
    messages: Sequence[Message], name: str
) -> tuple[list[str], list[dict[str, Any]]]:
    system: list[str] = []
    out: list[dict[str, Any]] = []
    names: dict[
        str, str
    ] = {}  # tool-call id -> function name, for the functionResponse

    def push(role: str, parts: list[dict[str, Any]]) -> None:
        if not parts:
            return

        if out and out[-1]["role"] == role:
            out[-1]["parts"].extend(parts)
        else:
            out.append({"role": role, "parts": list(parts)})

    for message in messages:
        if isinstance(message, (SystemMessage, DeveloperMessage)):
            for part in message.parts:
                if not isinstance(part, TextPart):
                    raise InvalidRequestError(
                        "A system message can only contain text.", provider=name
                    )

                if part.text.strip():
                    system.append(part.text)
        elif isinstance(message, HumanMessage):
            push("user", [_user_part(p, name) for p in message.parts if not _blank(p)])
        elif isinstance(message, AIMessage):
            for call in message.tool_calls:
                names[call.id] = call.name

            push("model", _model_parts(message, name))
        elif isinstance(message, ToolMessage):
            push("user", [_function_response(message, names, name)])
        else:  # pragma: no cover - the Message union is closed
            raise InvalidRequestError(
                f"Cannot send a {type(message).__name__} to Gemini.", provider=name
            )

    return system, out


def _blank(part: Any) -> bool:
    return isinstance(part, TextPart) and not part.text.strip()


def _file_part(part: Any, name: str) -> dict[str, Any]:
    """An image, audio, video or document as ``inlineData`` (base64) or ``fileData`` (a URI)."""
    if part.source_type == "base64":
        if not part.media_type:
            raise UnsupportedMediaError(
                "Media sent as base64 needs a media_type (image/png, audio/mp3, application/pdf ...).",
                provider=name,
            )

        return {"inlineData": {"mimeType": part.media_type, "data": part.data}}

    data: dict[str, Any] = {"fileUri": part.data}

    if part.media_type:
        data["mimeType"] = part.media_type

    return {"fileData": data}


def _user_part(part: Any, name: str) -> dict[str, Any]:
    if isinstance(part, TextPart):
        return {"text": part.text}

    if isinstance(part, (ImagePart, AudioPart, VideoPart)):
        return _file_part(part, name)

    if isinstance(part, DocumentPart):
        if part.source_type == "text":
            return {"text": part.data}

        return _file_part(part, name)

    if isinstance(part, ProviderPart) and part.provider == _PROVIDER:
        return dict(part.data)

    raise InvalidRequestError(
        f"Gemini cannot read '{part.type}' content in a user message.", provider=name
    )


def _model_parts(message: AIMessage, name: str) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    pending: list[tuple[str, str]] = []  # (signature, where) not yet attached to a part
    on_call: dict[str, str] = {}  # tool-call id -> signature

    for part in message.parts:
        if isinstance(part, ReasoningPart):
            if not part.signature:
                continue  # reasoning without a Gemini signature (another provider's) cannot be sent back

            where = str(part.provider_data.get("gemini_on") or "")

            if where.startswith("call:"):
                on_call[where[5:]] = part.signature
            else:
                pending.append((part.signature, where))
        elif isinstance(part, TextPart):
            if part.text.strip():
                entry: dict[str, Any] = {"text": part.text}

                if pending:
                    entry["thoughtSignature"] = pending.pop(0)[0]

                parts.append(entry)
        elif isinstance(part, ProviderPart):
            if part.provider == _PROVIDER:
                parts.append(dict(part.data))
        else:
            raise InvalidRequestError(
                f"Gemini cannot take '{part.type}' content in a model message.",
                provider=name,
            )

    for index, call in enumerate(message.tool_calls):
        entry = {
            "functionCall": {
                "id": call.id,
                "name": call.name,
                "args": dict(call.arguments),
            }
        }
        signature = on_call.get(call.id) or (
            pending.pop(0)[0] if index == 0 and pending else None
        )

        if signature:
            entry["thoughtSignature"] = signature

        calls.append(entry)

    return parts + calls


def _function_response(
    message: ToolMessage, names: Mapping[str, str], name: str
) -> dict[str, Any]:
    function = names.get(message.tool_call_id)

    if function is None:
        raise InvalidRequestError(
            f"Tool result for call {message.tool_call_id!r} has no matching tool call earlier in the conversation; "
            "Gemini needs the function name.",
            provider=name,
        )

    texts: list[str] = []

    for part in message.parts:
        if isinstance(part, TextPart):
            texts.append(part.text)
        elif isinstance(part, ProviderPart):
            continue
        else:
            raise UnsupportedMediaError(
                f"Gemini tool results carry text only here; got '{part.type}'. Describe the media in text or send it in a user message.",
                provider=name,
            )

    text = "\n".join(texts)
    response: dict[str, Any] = {
        "error" if message.is_error else "result": _as_json(text)
    }

    return {
        "functionResponse": {
            "id": message.tool_call_id,
            "name": function,
            "response": response,
        }
    }


def _as_json(text: str) -> Any:
    """A tool result as JSON when it is JSON (so the model sees structure), else the text."""
    try:
        return json.loads(text)
    except ValueError:
        return text


# ------------------------------------------------------------------- parameters


def _generation_config(
    request: ChatRequest, traits: config.ModelTraits | None, model: str, name: str
) -> dict[str, Any]:
    given = {
        key: value
        for key, value in (
            ("temperature", request.temperature),
            ("topP", request.top_p),
            ("topK", request.top_k),
        )
        if value is not None
    }

    if given and traits is not None and not traits.sampling:
        raise UnsupportedParameterError(
            f"{model} does not take temperature, top_p or top_k (Google says to remove them). Remove them.",
            parameter="temperature" if request.temperature is not None else "top_p",
            provider=name,
            model=model,
        )

    generation: dict[str, Any] = dict(given)

    if request.max_tokens is not None:
        generation["maxOutputTokens"] = request.max_tokens  # includes thinking tokens

    if request.stop:
        if len(request.stop) > 5:
            raise UnsupportedParameterError(
                "Gemini accepts at most 5 stop sequences.",
                parameter="stop",
                provider=name,
                model=model,
            )

        generation["stopSequences"] = list(request.stop)

    if request.seed is not None:
        generation["seed"] = request.seed

    if request.presence_penalty is not None:
        generation["presencePenalty"] = request.presence_penalty

    if request.frequency_penalty is not None:
        generation["frequencyPenalty"] = request.frequency_penalty

    return generation


def _apply_tools(
    request: ChatRequest, body: dict[str, Any], model: str, name: str
) -> None:
    if not request.tools:
        return

    if request.parallel_tool_calls is False:
        raise UnsupportedParameterError(
            "Gemini cannot be told to make one tool call at a time. Remove parallel_tool_calls=False.",
            parameter="parallel_tool_calls",
            provider=name,
            model=model,
        )

    declarations: list[dict[str, Any]] = []
    hosted: list[dict[str, Any]] = []

    for tool in request.tools:
        if tool.type == "builtin" and "hosted" in tool.provider_data:
            kind = tool.provider_data["hosted"]

            if kind not in _HOSTED:
                raise UnsupportedFeatureError(f"Gemini has no hosted {kind}.", features=[f"hosted_{kind}"], provider=name, model=model)

            hosted.append({_HOSTED[kind]: {}})
            continue

        declaration: dict[str, Any] = {
            "name": tool.name,
            "description": tool.description,
        }

        if tool.parameters.get("properties"):
            declaration["parametersJsonSchema"] = tool.parameters

        declarations.append(declaration)

    body["tools"] = ([{"functionDeclarations": declarations}] if declarations else []) + hosted
    choice = request.tool_choice
    mode: dict[str, Any] | None = None

    if choice.mode == "none":
        mode = {"mode": "NONE"}
    elif choice.mode == "required":
        mode = {"mode": "ANY"}
    elif choice.mode == "tool":
        mode = {"mode": "ANY", "allowedFunctionNames": [choice.name]}

    if mode is not None:
        body["toolConfig"] = {"functionCallingConfig": mode}


def _apply_response_format(
    request: ChatRequest, generation: dict[str, Any], model: str, name: str
) -> None:
    fmt = request.response_format

    if fmt.type == "regex":
        raise UnsupportedFeatureError(
            "Gemini cannot constrain output with a regex. Use a json schema (an enum for a fixed set of answers).",
            features=["regex_output"],
            provider=name,
            model=model,
        )

    if fmt.type == "json_object":
        generation["responseMimeType"] = "application/json"
    elif fmt.type == "json_schema":
        generation["responseMimeType"] = "application/json"
        generation["responseJsonSchema"] = fmt.provider_schema()


def _apply_reasoning(
    request: ChatRequest,
    generation: dict[str, Any],
    traits: config.ModelTraits | None,
    model: str,
    name: str,
) -> None:
    reasoning = request.reasoning

    if reasoning.is_empty:
        return

    def refuse(message: str, parameter: str) -> UnsupportedParameterError:
        return UnsupportedParameterError(
            message, parameter=parameter, provider=name, model=model
        )

    thinking: dict[str, Any] = {}

    if reasoning.effort in config.OFF_LEVELS:
        if reasoning.budget_tokens:
            raise refuse(
                "reasoning cannot be both off and have budget_tokens.",
                "reasoning.budget_tokens",
            )

        if traits is None or traits.off == "budget":
            thinking["thinkingBudget"] = 0
        elif traits.off == "minimal":
            thinking["thinkingLevel"] = (
                "minimal"  # Google: this may still think a little
            )
        else:
            raise refuse(
                f"{model} cannot turn thinking off (it always thinks). Lower the cost with reasoning='low' instead.",
                "reasoning.effort",
            )
    elif reasoning.budget_tokens is not None:
        if traits is not None and not traits.budget:
            raise refuse(
                f"{model} takes a thinking level, not a token budget. Use reasoning='low' (or {', '.join(traits.levels)}).",
                "reasoning.budget_tokens",
            )

        if traits is not None and traits.budget_range is not None:
            low, high = traits.budget_range

            if not low <= reasoning.budget_tokens <= high:
                raise refuse(
                    f"{model} takes a thinking budget between {low} and {high} tokens; got {reasoning.budget_tokens}.",
                    "reasoning.budget_tokens",
                )

        thinking["thinkingBudget"] = reasoning.budget_tokens
    elif reasoning.effort is not None:
        if traits is not None:
            if not traits.levels:
                raise refuse(
                    f"{model} takes a token budget, not a level. Use reasoning=<budget_tokens> (for example 1024) instead.",
                    "reasoning.effort",
                )

            reasoning.require_effort(traits.levels, provider=name, model=model)

        thinking["thinkingLevel"] = reasoning.effort

    if reasoning.include_thoughts or reasoning.summary is not None:
        thinking["includeThoughts"] = True

    if thinking:
        generation["thinkingConfig"] = thinking


def _merge_options(options: Mapping[str, Any], body: dict[str, Any]) -> None:
    """``provider_options['gemini']`` goes into the body as-is: dicts merge, and ``tools`` are added to ours.

    Use it for Gemini-only features: ``{"tools": [{"googleSearch": {}}]}``, ``safetySettings``, ``cachedContent``,
    ``generationConfig.mediaResolution`` ...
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


def usage_from_gemini(raw: Mapping[str, Any] | None) -> Usage:
    """Orqestra ``Usage`` from ``usageMetadata`` (cached tokens counted, thinking tokens added to the output)."""
    return Usage.from_provider(raw, provider=_PROVIDER)


def finish_from_gemini(
    reason: str | None, *, has_tool_calls: bool = False
) -> FinishReason:
    """Orqestra finish reason from Gemini's ``finishReason`` (``STOP`` with function calls means ``tool_calls``)."""
    if reason is None:
        return "tool_calls" if has_tool_calls else "stop"

    finish = _FINISH.get(reason.upper(), "other")

    return "tool_calls" if finish == "stop" and has_tool_calls else finish


def citations_from(metadata: Mapping[str, Any]) -> list[Citation]:
    """Sources from ``groundingMetadata`` (Google Search / URL context), one per grounding chunk."""
    found: list[Citation] = []

    for chunk in metadata.get("groundingChunks") or []:
        source = chunk.get("web") or chunk.get("retrievedContext") or {}

        if isinstance(source, Mapping) and (source.get("uri") or source.get("title")):
            found.append(
                Citation(
                    title=source.get("title"),
                    url=source.get("uri"),
                    provider_data=dict(chunk),
                )
            )

    return found


def parse_response(
    data: Mapping[str, Any],
    request: ChatRequest,
    headers: Mapping[str, str],
    *,
    name: str = _PROVIDER,
) -> ChatResponse:
    """Build the ``ChatResponse`` from a complete ``generateContent`` reply."""
    model = request.model or ""
    candidates = data.get("candidates")
    feedback = data.get("promptFeedback") or {}
    lowered = {k.lower(): v for k, v in headers.items()}
    common: dict[str, Any] = {
        "id": data.get("responseId"),
        "request_id": request.request_id,
        "provider_request_id": lowered.get("x-goog-request-id"),
        "model": str(data.get("modelVersion") or model),
        "provider": name,
        "usage": usage_from_gemini(data.get("usageMetadata")),
    }

    if not isinstance(candidates, list) or not candidates:
        block = feedback.get("blockReason")

        if not block:
            raise InvalidResponseError(
                f"{name} returned no candidates.", provider=name, model=model
            )

        return ChatResponse(
            message=AIMessage(
                "",
                refusal=Refusal(
                    reason=f"Blocked by Gemini ({block}).", provider_data=dict(feedback)
                ),
            ),
            finish_reason="content_filter",
            provider_data={"promptFeedback": dict(feedback)},
            **common,
        )

    candidate = candidates[0]
    content: list[Any] = []
    calls: list[ToolCall] = []

    for part in (candidate.get("content") or {}).get("parts") or []:
        if not isinstance(part, Mapping):
            continue

        signature = part.get("thoughtSignature")
        call = part.get("functionCall")

        if isinstance(call, Mapping):
            arguments = call.get("args")
            made = ToolCall.from_arguments(
                str(call.get("name") or "unknown"),
                arguments if isinstance(arguments, Mapping) else {},
                id=call.get("id"),
            )
            calls.append(made)

            if signature:
                content.append(
                    ReasoningPart(
                        signature=signature,
                        provider_data={"gemini_on": f"call:{made.id}"},
                    )
                )
        elif part.get("thought") is True:
            content.append(
                ReasoningPart(
                    text=str(part.get("text") or ""), signature=signature or None
                )
            )
        elif "text" in part:
            text = str(part.get("text") or "")

            if signature:
                content.append(
                    ReasoningPart(
                        signature=signature, provider_data={"gemini_on": "text"}
                    )
                )

            if text:
                content.append(TextPart(text=text))
        else:
            kind = next((key for key in _PASSTHROUGH_KEYS if key in part), None)

            if kind:
                content.append(
                    ProviderPart(provider=_PROVIDER, kind=kind, data=dict(part))
                )

    reason = candidate.get("finishReason")
    finish = finish_from_gemini(
        reason if isinstance(reason, str) else None, has_tool_calls=bool(calls)
    )
    refusal = None

    if finish in ("content_filter", "refusal") and not calls:
        said = "".join(p.text for p in content if isinstance(p, TextPart))
        refusal = Refusal(
            reason=said
            or str(
                candidate.get("finishMessage")
                or f"The model declined to answer ({reason})."
            ),
            provider_data={
                k: candidate[k]
                for k in ("finishReason", "finishMessage", "safetyRatings")
                if k in candidate
            },
        )

    extra: dict[str, Any] = {
        key: candidate[key]
        for key in (
            "finishReason",
            "finishMessage",
            "safetyRatings",
            "groundingMetadata",
            "urlContextMetadata",
        )
        if candidate.get(key) is not None
    }

    grounding = candidate.get("groundingMetadata")

    if isinstance(grounding, Mapping):
        common["usage"] = with_hosted_calls(common["usage"], "gemini", "web_search", len(grounding.get("webSearchQueries") or []))
        found = citations_from(grounding)
        text_parts = [p for p in content if isinstance(p, TextPart)]

        if found and text_parts:
            text_parts[-1].citations.extend(found)

    return ChatResponse(
        message=AIMessage(content, tool_calls=calls, refusal=refusal),
        finish_reason=finish,
        provider_data=extra,
        **common,
    )
