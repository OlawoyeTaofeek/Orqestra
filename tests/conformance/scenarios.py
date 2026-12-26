# tests/conformance/scenarios.py
"""What the conformance suite needs to know about each wire format, and the list of providers to test.

A ``Wire`` writes replies the way a provider's server would (text, tool calls, streams, errors) and reads back what the
adapter sent, so ``test_providers.py`` can state each rule once, in neutral terms, and check it on every provider.

Adding a provider: add one ``Case``. ``test_every_registered_provider_is_covered`` fails until you do.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import httpx2

import orqestra as oq

Call = tuple[str, str, dict[str, Any]]  # id, name, arguments


def _sse(events: Sequence[Mapping[str, Any]], *, named: bool = False, done: bool = False) -> str:
    lines = [(f"event: {e['type']}\n" if named else "") + f"data: {json.dumps(e)}\n\n" for e in events]

    return "".join(lines) + ("data: [DONE]\n\n" if done else "")


class Wire:
    """One wire format. Token usage is always 12 in, 5 out."""

    def reply(self, text: str = "", calls: Sequence[Call] = ()) -> dict[str, Any]:
        raise NotImplementedError

    def stream(self, pieces: Sequence[str] = (), calls: Sequence[Call] = (), *, finish: bool = True) -> str:
        """The stream body. ``finish=False`` stops after the content, as a dropped connection does."""
        raise NotImplementedError

    def error(self, status: int, message: str) -> dict[str, Any]:
        raise NotImplementedError

    # what the adapter sent
    def system_text(self, body: Mapping[str, Any]) -> str:
        raise NotImplementedError

    def tool_names(self, body: Mapping[str, Any]) -> list[str]:
        raise NotImplementedError

    def tool_results(self, body: Mapping[str, Any]) -> list[str]:
        """The text of every tool result in the request, in order."""
        raise NotImplementedError

    def has_image(self, body: Mapping[str, Any]) -> bool:
        raise NotImplementedError


class ChatCompletions(Wire):
    usage: ClassVar[dict[str, int]] = {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}

    @staticmethod
    def _calls(calls: Sequence[Call]) -> list[dict[str, Any]]:
        return [
            {"index": i, "id": id_, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            for i, (id_, name, args) in enumerate(calls)
        ]

    def reply(self, text: str = "", calls: Sequence[Call] = ()) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": text or None}

        if calls:
            message["tool_calls"] = self._calls(calls)

        return {
            "id": "r1",
            "model": "m",
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": self.usage,
        }

    def stream(self, pieces: Sequence[str] = (), calls: Sequence[Call] = (), *, finish: bool = True) -> str:
        def chunk(delta: dict[str, Any], reason: str | None = None) -> dict[str, Any]:
            return {"id": "r1", "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}

        events = [chunk({"role": "assistant", "content": ""}), *(chunk({"content": p}) for p in pieces)]

        for call in self._calls(calls):  # the arguments arrive in two fragments, as they do in production
            arguments = call["function"]["arguments"]
            events.append(chunk({"tool_calls": [{**call, "function": {"name": call["function"]["name"], "arguments": arguments[:4]}}]}))
            events.append(chunk({"tool_calls": [{"index": call["index"], "function": {"arguments": arguments[4:]}}]}))

        if finish:
            events.append(chunk({}, "tool_calls" if calls else "stop"))
            events.append({"id": "r1", "model": "m", "choices": [], "usage": self.usage})

        return _sse(events, done=finish)

    def error(self, status: int, message: str) -> dict[str, Any]:
        return {"error": {"message": message, "type": "error", "code": None}}

    def system_text(self, body: Mapping[str, Any]) -> str:
        return "".join(m["content"] for m in body["messages"] if m["role"] == "system")

    def tool_names(self, body: Mapping[str, Any]) -> list[str]:
        return [t["function"]["name"] for t in body.get("tools", [])]

    def tool_results(self, body: Mapping[str, Any]) -> list[str]:
        return [m["content"] for m in body["messages"] if m["role"] == "tool"]

    def has_image(self, body: Mapping[str, Any]) -> bool:
        return "image_url" in json.dumps(body["messages"])


class AnthropicMessages(Wire):
    def reply(self, text: str = "", calls: Sequence[Call] = ()) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
        content += [{"type": "tool_use", "id": id_, "name": name, "input": args} for id_, name, args in calls]

        return {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "content": content,
            "stop_reason": "tool_use" if calls else "end_turn",
            "usage": {"input_tokens": 12, "output_tokens": 5},
        }

    def stream(self, pieces: Sequence[str] = (), calls: Sequence[Call] = (), *, finish: bool = True) -> str:
        events: list[dict[str, Any]] = [
            {"type": "message_start", "message": {"id": "msg_1", "model": "m", "content": [], "usage": {"input_tokens": 12, "output_tokens": 1}}}
        ]
        index = 0

        if pieces:
            events.append({"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}})
            events += [{"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": p}} for p in pieces]

            if finish:
                events.append({"type": "content_block_stop", "index": index})

            index += 1

        for id_, name, args in calls:
            block = {"type": "tool_use", "id": id_, "name": name, "input": {}}
            text = json.dumps(args)
            events.append({"type": "content_block_start", "index": index, "content_block": block})
            events += [
                {"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": part}}
                for part in (text[:4], text[4:])
            ]
            events.append({"type": "content_block_stop", "index": index})
            index += 1

        if finish:
            events.append({"type": "message_delta", "delta": {"stop_reason": "tool_use" if calls else "end_turn"}, "usage": {"output_tokens": 5}})
            events.append({"type": "message_stop"})

        return _sse(events, named=True)

    def error(self, status: int, message: str) -> dict[str, Any]:
        kind = {401: "authentication_error", 429: "rate_limit_error", 500: "api_error"}.get(status, "invalid_request_error")

        return {"type": "error", "error": {"type": kind, "message": message}}

    def system_text(self, body: Mapping[str, Any]) -> str:
        system = body.get("system", "")

        return system if isinstance(system, str) else "".join(b["text"] for b in system)

    def tool_names(self, body: Mapping[str, Any]) -> list[str]:
        return [t["name"] for t in body.get("tools", [])]

    def _blocks(self, body: Mapping[str, Any]) -> list[dict[str, Any]]:
        return [b for m in body["messages"] if isinstance(m["content"], list) for b in m["content"]]

    def tool_results(self, body: Mapping[str, Any]) -> list[str]:
        found = [b["content"] for b in self._blocks(body) if b["type"] == "tool_result"]

        return [c if isinstance(c, str) else "".join(p["text"] for p in c) for c in found]

    def has_image(self, body: Mapping[str, Any]) -> bool:
        return any(b["type"] == "image" for b in self._blocks(body))


class GeminiGenerate(Wire):
    usage: ClassVar[dict[str, int]] = {"promptTokenCount": 12, "candidatesTokenCount": 5, "totalTokenCount": 17}

    def _chunk(self, parts: list[dict[str, Any]], *, last: bool) -> dict[str, Any]:
        candidate: dict[str, Any] = {"content": {"role": "model", "parts": parts}}
        chunk: dict[str, Any] = {"candidates": [candidate], "modelVersion": "m", "responseId": "r1"}

        if last:
            candidate["finishReason"] = "STOP"
            chunk["usageMetadata"] = self.usage

        return chunk

    @staticmethod
    def _parts(calls: Sequence[Call]) -> list[dict[str, Any]]:
        return [{"functionCall": {"id": id_, "name": name, "args": args}} for id_, name, args in calls]

    def reply(self, text: str = "", calls: Sequence[Call] = ()) -> dict[str, Any]:
        return self._chunk([*([{"text": text}] if text else []), *self._parts(calls)], last=True)

    def stream(self, pieces: Sequence[str] = (), calls: Sequence[Call] = (), *, finish: bool = True) -> str:
        parts = [[{"text": p}] for p in pieces] + [[p] for p in self._parts(calls)]

        return _sse([self._chunk(p, last=finish and i == len(parts) - 1) for i, p in enumerate(parts)])

    def error(self, status: int, message: str) -> dict[str, Any]:
        kind = {401: "UNAUTHENTICATED", 429: "RESOURCE_EXHAUSTED", 500: "INTERNAL"}.get(status, "INVALID_ARGUMENT")

        return {"error": {"code": status, "message": message, "status": kind}}

    def system_text(self, body: Mapping[str, Any]) -> str:
        return "".join(p["text"] for p in body.get("systemInstruction", {}).get("parts", []))

    def tool_names(self, body: Mapping[str, Any]) -> list[str]:
        return [d["name"] for t in body.get("tools", []) for d in t.get("functionDeclarations", [])]

    def tool_results(self, body: Mapping[str, Any]) -> list[str]:
        return [json.dumps(p["functionResponse"]["response"]) for c in body["contents"] for p in c["parts"] if "functionResponse" in p]

    def has_image(self, body: Mapping[str, Any]) -> bool:
        return any("inlineData" in p for c in body["contents"] for p in c["parts"])


class OpenAIResponses(Wire):
    usage: ClassVar[dict[str, int]] = {"input_tokens": 12, "output_tokens": 5, "total_tokens": 17}

    @staticmethod
    def _items(text: str, calls: Sequence[Call]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []

        if text:
            content = [{"type": "output_text", "text": text, "annotations": []}]
            items.append({"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": content})

        items += [
            {"type": "function_call", "id": f"fc_{id_}", "call_id": id_, "name": name, "arguments": json.dumps(args), "status": "completed"}
            for id_, name, args in calls
        ]

        return items

    def reply(self, text: str = "", calls: Sequence[Call] = ()) -> dict[str, Any]:
        return {"id": "resp_1", "object": "response", "status": "completed", "model": "m", "output": self._items(text, calls), "usage": self.usage}

    def stream(self, pieces: Sequence[str] = (), calls: Sequence[Call] = (), *, finish: bool = True) -> str:
        events: list[dict[str, Any]] = [{"type": "response.created", "response": {"id": "resp_1", "model": "m", "status": "in_progress"}}]

        for index, item in enumerate(self._items("".join(pieces), calls)):
            if item["type"] == "message":
                events.append({"type": "response.output_item.added", "output_index": index, "item": {"type": "message", "id": "msg_1"}})
                events += [{"type": "response.output_text.delta", "output_index": index, "content_index": 0, "delta": p} for p in pieces]
            else:
                events.append({"type": "response.output_item.added", "output_index": index, "item": {**item, "arguments": ""}})
                events += [
                    {"type": "response.function_call_arguments.delta", "output_index": index, "delta": part}
                    for part in (item["arguments"][:4], item["arguments"][4:])
                ]

            if finish:
                events.append({"type": "response.output_item.done", "output_index": index, "item": item})

        if finish:
            events.append({"type": "response.completed", "response": self.reply("".join(pieces), calls)})

        return _sse(events, named=True)

    def error(self, status: int, message: str) -> dict[str, Any]:
        return {"error": {"message": message, "type": "error", "code": None}}

    def system_text(self, body: Mapping[str, Any]) -> str:
        return str(body.get("instructions") or "") + json.dumps([i for i in body["input"] if i.get("role") in ("system", "developer")])

    def tool_names(self, body: Mapping[str, Any]) -> list[str]:
        return [t["name"] for t in body.get("tools", [])]

    def tool_results(self, body: Mapping[str, Any]) -> list[str]:
        return [i["output"] for i in body["input"] if i.get("type") == "function_call_output"]

    def has_image(self, body: Mapping[str, Any]) -> bool:
        return "input_image" in json.dumps(body["input"])


CHAT, MESSAGES, GEMINI, RESPONSES = ChatCompletions(), AnthropicMessages(), GeminiGenerate(), OpenAIResponses()


@dataclass(frozen=True)
class Case:
    """One provider under test. ``name`` is its registered name; ``model`` any chat model it would accept."""

    name: str
    wire: Wire = field(default=CHAT)
    model: str = "conformance-model"
    options: dict[str, Any] = field(default_factory=dict)


CASES = [
    Case("anthropic", MESSAGES, "claude-sonnet-5-5"),
    Case("gemini", GEMINI, "gemini-2.5-flash"),
    Case("openai", RESPONSES, "gpt-4o-mini"),
    Case("openai_chat", CHAT, "gpt-4o-mini"),
    Case("openai_style", options={"base_url": "http://gpu-box:8000/v1"}),
    *(
        Case(name)
        for name in ("deepseek", "fireworks", "groq", "huggingface", "mistral", "moonshot", "ollama", "openrouter", "qwen", "together", "xai")
    ),
]

ALIASES = {"google": "gemini", "dashscope": "qwen", "openai_responses": "openai", "openai_compat": "openai_style"}
"""Second names for a provider that is already a ``Case``."""

Handler = Callable[[httpx2.Request], httpx2.Response]


class Server:
    """Plays the provider: answers each request with the next body and records what was sent."""

    def __init__(self, *bodies: dict[str, Any] | str | httpx2.Response | Exception) -> None:
        self.bodies = list(bodies)
        self.sent: list[dict[str, Any]] = []
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        self.sent.append(json.loads(request.content))
        body = self.bodies[min(len(self.sent), len(self.bodies)) - 1]

        if isinstance(body, Exception):
            raise body

        if isinstance(body, httpx2.Response):
            return body

        if isinstance(body, str):
            return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})

        return httpx2.Response(200, json=body)


def client(case: Case, server: Server) -> oq.LLM:
    """An ``LLM`` whose only fake part is the network."""
    factory = oq.providers.get_provider_factory(case.name)
    provider = factory(api_key="test-key-123", transport=httpx2.MockTransport(server), **case.options)

    return oq.LLM(
        f"{case.name}:{case.model}",
        settings=oq.Settings(),
        providers={case.name: provider},
        bus=oq.events.EventBus(),
        clock=oq.testing.FakeClock(),
        retry=oq.Retry(max_attempts=1),
    )
