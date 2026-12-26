"""A model the provider lists but will not serve to this account must not stop the chain."""

from __future__ import annotations

import httpx2
import pytest

import orqestra as oq
from orqestra.llm.providers.together import TogetherProvider

DEAD = "meta-llama/Llama-3.3-70B-Instruct-Turbo"
ALIVE = "Qwen/Qwen3.5-9B"

# What Together really answers (2026-12-17).
REFUSED = {
    "id": "abc",
    "error": {
        "message": f"Unable to access non-serverless model {DEAD}. Please visit https://api.together.ai/models/{DEAD} "
        "to create and start a new dedicated endpoint for the model.",
        "type": "invalid_request_error",
        "param": None,
        "code": "model_not_available",
    },
}


def answer(request: httpx2.Request) -> httpx2.Response:
    if DEAD.encode() in request.content:
        return httpx2.Response(400, json=REFUSED)

    if b'"stream":true' in request.content.replace(b" ", b""):
        chunk = '{"id":"1","choices":[{"index":0,"delta":{"content":"pong"},"finish_reason":"stop"}]}'
        return httpx2.Response(200, text=f"data: {chunk}\n\ndata: [DONE]\n\n", headers={"content-type": "text/event-stream"})

    message = {"role": "assistant", "content": "pong"}
    return httpx2.Response(200, json={"id": "1", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})


def client(*models: str) -> oq.LLM:
    provider = TogetherProvider(api_key="test-key-123", transport=httpx2.MockTransport(answer))
    return oq.LLM(models=[f"together:{name}" for name in models], providers={"together": provider})


def test_it_is_a_model_not_found_error() -> None:
    with pytest.raises(oq.errors.ModelNotFoundError) as info:
        client(DEAD).chat("ping")

    assert info.value.provider_code == "model_not_available"
    assert info.value.fallback_eligible and not info.value.retryable
    assert "dedicated endpoint" in str(info.value)


def test_chat_goes_on_to_the_next_model() -> None:
    assert client(DEAD, ALIVE).chat("ping").text == "pong"


def test_a_stream_goes_on_to_the_next_model() -> None:
    assert client(DEAD, ALIVE).stream("ping").collect().text == "pong"
