# tests/unit/llm/providers/test_key_redaction.py
"""A server that repeats the API key in its answer must not put the key in our errors or events."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx2
import pytest

import orqestra as oq

KEY = "sk-live-THIS-MUST-NOT-LEAK-123456"
PROVIDERS = ["groq", "openai", "anthropic", "gemini", "huggingface"]
ERROR = {"type": "error", "message": f"bad key {KEY}", "error": {"type": "invalid", "message": f"bad key {KEY}"}}

BAD_ANSWERS: dict[str, Callable[[httpx2.Request], httpx2.Response]] = {
    "error status": lambda _: httpx2.Response(401, json=ERROR),
    "plain text error": lambda _: httpx2.Response(500, text=f"denied for {KEY}"),
    "not JSON": lambda _: httpx2.Response(200, text=f"<html>{KEY}</html>"),
    "error event": lambda _: httpx2.Response(200, text=f"data: {json.dumps(ERROR)}\n\n"),
    "malformed event": lambda _: httpx2.Response(200, text=f"data: {{{KEY}\n\n"),
}


def client(name: str, handler: Callable[[httpx2.Request], httpx2.Response]) -> oq.LLM:
    provider = oq.providers.get_provider_factory(name)(api_key=KEY, transport=httpx2.MockTransport(handler))

    return oq.LLM(
        f"{name}:some-model", settings=oq.Settings(), providers={name: provider}, retry=oq.Retry(max_attempts=1)
    )


@pytest.mark.parametrize("streaming", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("answer", BAD_ANSWERS)
@pytest.mark.parametrize("name", PROVIDERS)
def test_the_key_is_removed_from_errors_and_events(name: str, answer: str, streaming: bool) -> None:
    llm = client(name, BAD_ANSWERS[answer])

    with llm.bus.record() as log, pytest.raises(oq.OrqestraError) as caught:
        if streaming:
            llm.stream("x").collect()
        else:
            llm.chat("x")

    error = caught.value
    seen = [str(error), repr(error), json.dumps(error.to_dict(), default=str), *(repr(event) for event in log)]

    assert not [text for text in seen if KEY in text]


def test_the_models_own_answer_is_never_changed() -> None:
    body = {"choices": [{"message": {"role": "assistant", "content": f"You wrote {KEY}"}, "finish_reason": "stop"}]}

    assert client("groq", lambda _: httpx2.Response(200, json=body)).chat("x").text == f"You wrote {KEY}"
