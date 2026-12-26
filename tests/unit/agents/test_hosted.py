"""oq.hosted: provider tools declared per provider, charged in usage, with a fallback where a provider has none."""

from __future__ import annotations

from typing import Any

import pytest

import orqestra as oq
from orqestra.core.blocks import TextPart
from orqestra.core.types import ChatRequest
from orqestra.errors import ConfigurationError, UnsupportedFeatureError
from orqestra.llm.pricing import Price, apply_cost
from orqestra.llm.providers.anthropic import translate as anthropic
from orqestra.llm.providers.gemini import translate as gemini
from orqestra.llm.providers.openai import responses_translate as openai
from orqestra.messages import user
from orqestra.testing import FakeClock, FakeProvider, Reply
from orqestra.toolkit import SearchHit
from orqestra.toolkit.testing import offline, search


def request(*tools: Any) -> ChatRequest:
    return ChatRequest(messages=[user("hi")], model="m", tools=[tool.spec for tool in tools])


def look_up(city: str) -> str:
    """Look a city up."""
    return city


def test_each_provider_gets_its_own_hosted_tools() -> None:
    lookup = oq.tools.tool(look_up, name="lookup")
    searching = oq.hosted.web_search(max_uses=3, allowed_domains=["cbn.gov.ng"], country="NG")
    coding = oq.hosted.code_execution()

    body = openai.build_request(request(lookup, searching, coding), model="gpt-4o-mini", stream=False)
    assert body["tools"][1:] == [
        {"type": "web_search", "filters": {"allowed_domains": ["cbn.gov.ng"]}, "user_location": {"type": "approximate", "country": "NG"}},
        {"type": "code_interpreter", "container": {"type": "auto"}},
    ]
    assert body["max_tool_calls"] == 3 and body["tools"][0]["type"] == "function"

    wire = anthropic.build_request(request(searching, coding), model="claude-haiku-5-5", stream=False).body
    assert wire["tools"] == [
        {"type": "web_search_20250305", "name": "web_search", "max_uses": 3, "allowed_domains": ["cbn.gov.ng"], "user_location": {"type": "approximate", "country": "NG"}},
        {"type": "code_execution_20250825", "name": "code_execution"},
    ]

    assert gemini.build_request(request(lookup, searching), model="gemini-3.5-flash-lite")["tools"][1:] == [{"google_search": {}}]
    assert gemini.build_request(request(searching), model="gemini-3.5-flash-lite")["tools"] == [{"google_search": {}}]

    filing = oq.hosted.file_search(vector_store_ids=["vs_1"], max_num_results=4)
    assert openai.build_request(request(filing), model="gpt-4o-mini", stream=False)["tools"] == [{"type": "file_search", "vector_store_ids": ["vs_1"], "max_num_results": 4}]

    with pytest.raises(UnsupportedFeatureError, match="Gemini has no hosted file_search"):
        gemini.build_request(request(filing), model="gemini-3.5-flash-lite")


def test_hosted_searches_are_counted_and_charged_in_usage() -> None:
    reply = {
        "id": "r",
        "status": "completed",
        "model": "gpt-4o-mini",
        "output": [
            {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search", "query": "CBN rate"}},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "23%.", "annotations": [{"type": "url_citation", "url": "https://cbn.gov.ng/x", "title": "CBN", "start_index": 0, "end_index": 3}]}]},
        ],
        "usage": {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100},
    }
    response = openai.parse_response(reply, request(), {})

    assert response.usage.provider_data["hosted_tool_calls"] == {"web_search": 1}
    priced = apply_cost(response.usage, Price(input=0.15, output=0.6))
    assert priced.cost_usd == pytest.approx(0.00015 + 0.00006 + 0.010)
    assert [c.url for part in response.message.content if isinstance(part, TextPart) for c in part.citations] == ["https://cbn.gov.ng/x"]

    usage = anthropic.usage_from_anthropic({"input_tokens": 10, "output_tokens": 5, "server_tool_use": {"web_search_requests": 2}})
    assert usage.provider_data["hosted_tool_cost_usd"] == pytest.approx(0.02)

    grounded = gemini.parse_response(
        {"candidates": [{"content": {"parts": [{"text": "Yes."}]}, "finishReason": "STOP", "groundingMetadata": {"webSearchQueries": ["a", "b"], "groundingChunks": [{"web": {"uri": "https://g.example", "title": "G"}}]}}], "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2}},
        request(),
        {},
    )
    assert grounded.usage.provider_data["hosted_tool_calls"] == {"web_search": 2}
    assert apply_cost(grounded.usage, None).cost_usd is None  # an unknown model price stays unknown


def test_a_provider_without_hosted_search_uses_the_fallback() -> None:
    fake = FakeProvider([Reply.tool("web_search", query="Lagos BRT"), "Here."])
    llm = oq.LLM("fake:m", settings=oq.Settings(), providers={"fake": fake}, clock=FakeClock())
    found = search([SearchHit(title="BRT", url="https://lamata.example/brt")])
    agent = oq.Agent(llm, tools=[oq.hosted.web_search(fallback=oq.toolkit.web_search(backend=found))])

    with offline(lambda request: None):  # type: ignore[arg-type, return-value]
        result = agent.run("BRT routes?")

    assert found.queries == ["Lagos BRT"] and [c.url for c in result.citations] == ["https://lamata.example/brt"]
    assert [spec.type for spec in fake.requests[0].tools] == ["function"]


def test_without_a_fallback_the_agent_refuses_before_calling_the_model() -> None:
    fake = FakeProvider(["never"])
    llm = oq.LLM("fake:m", settings=oq.Settings(), providers={"fake": fake}, clock=FakeClock())

    with pytest.raises(UnsupportedFeatureError, match="fake has no hosted web_search"):
        oq.Agent(llm, tools=[oq.hosted.web_search()]).run("hi")

    assert fake.requests == []


def test_hosted_options_are_checked() -> None:
    with pytest.raises(ConfigurationError, match="vector_store_id"):
        oq.hosted.file_search(vector_store_ids=[])

    with pytest.raises(ConfigurationError, match="max_uses"):
        oq.hosted.web_search(max_uses=0)

    assert repr(oq.hosted.web_search(country="KE")) == "oq.hosted.web_search(country='KE')"


def test_providers_limits_where_the_hosted_tool_is_used() -> None:
    fallback = oq.toolkit.web_search(backend=search([]))
    searching = oq.hosted.web_search(fallback=fallback, providers=["OpenAI", "anthropic"])

    assert searching.resolve("openai") is searching and searching.resolve("gemini") is fallback
    assert "providers=['anthropic', 'openai']" in repr(searching)
