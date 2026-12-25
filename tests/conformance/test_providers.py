# tests/conformance/test_providers.py
"""The provider contract (``core/protocols.py``), checked the same way on every built-in provider.

Real adapters, real client, fake network. A provider passes when an application cannot tell it from any other:
same text, same tool calls, same usage, same errors, same stream shape. Provider-only features are tested in
``tests/unit/llm/providers``.
"""

from __future__ import annotations

import httpx2
import pytest
from pydantic import BaseModel

import orqestra as oq
from tests.conformance.scenarios import ALIASES, CASES, Case, Server, client

each_provider = pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
LAGOS, ACCRA = ("call_1", "get_weather", {"city": "Lagos"}), ("call_2", "get_weather", {"city": "Accra"})
PIXEL = b"\x89PNG\r\n\x1a\n fake"


@oq.tool
def get_weather(city: str) -> str:
    """Weather for a city."""
    if city == "Atlantis":
        raise ValueError("no such city")

    return f"{city}: 31C"


class City(BaseModel):
    name: str
    country: str


def test_every_registered_provider_is_covered() -> None:
    covered = {c.name for c in CASES} | set(ALIASES) | {"fake"}

    assert set(oq.providers.provider_names()) <= covered, "add a Case in scenarios.py for the new provider"


# ----------------------------------------------------------------------- text
@each_provider
def test_text_system_prompt_and_usage(case: Case) -> None:
    server = Server(case.wire.reply("Bawo ni"))
    r = client(case, server).chat("Greet me in Yoruba", system="Be brief.")

    assert r.text == "Bawo ni" and r.finish_reason == "stop" and not r.has_tool_calls
    assert (r.usage.input_tokens, r.usage.output_tokens) == (12, 5)
    assert r.provider == server_name(case) and r.request_id
    assert "Be brief." in case.wire.system_text(server.sent[0])


def server_name(case: Case) -> str:
    """``r.provider`` is the adapter's own name, which an alias or a custom server may share."""
    return str(oq.providers.get_provider_factory(case.name)(api_key="k", **case.options).name)


@each_provider
def test_an_image_reaches_the_wire(case: Case) -> None:
    server = Server(case.wire.reply("a cat"))
    client(case, server).chat([oq.user("What is this?", oq.ImagePart.from_bytes(PIXEL, media_type="image/png"))])

    assert case.wire.has_image(server.sent[0])


@each_provider
def test_typed_output(case: Case) -> None:
    server = Server(case.wire.reply('{"name": "Lagos", "country": "Nigeria"}'))

    assert client(case, server).chat("A city", response_format=City).parsed == City(name="Lagos", country="Nigeria")


@each_provider
def test_the_request_is_not_changed_by_the_adapter(case: Case) -> None:
    messages = [oq.system("S"), oq.user("hi")]
    request = oq.types.ChatRequest(messages=messages, model=case.model, tools=[get_weather])
    before = request.to_json()
    client(case, Server(case.wire.reply("ok"))).chat(request)

    assert request.to_json() == before


# ---------------------------------------------------------------------- tools
@each_provider
def test_parallel_tool_calls_are_read(case: Case) -> None:
    server = Server(case.wire.reply(calls=[LAGOS, ACCRA]))
    r = client(case, server).chat("Weather?", tools=[get_weather])

    assert case.wire.tool_names(server.sent[0]) == ["get_weather"]
    assert r.finish_reason == "tool_calls"
    assert [(c.name, c.arguments) for c in r.tool_calls] == [LAGOS[1:], ACCRA[1:]]
    assert len({c.id for c in r.tool_calls}) == 2


@each_provider
@pytest.mark.parametrize("choice", ["none", "required", "get_weather"])
def test_tool_choice_is_translated_or_refused(case: Case, choice: str) -> None:
    """Never dropped silently: the request differs from ``auto``, or a clear error comes before the network."""
    auto, forced = Server(case.wire.reply("ok")), Server(case.wire.reply("ok"))
    client(case, auto).chat("x", tools=[get_weather])

    try:
        client(case, forced).chat("x", tools=[get_weather], tool_choice=choice)
    except (oq.errors.UnsupportedFeatureError, oq.errors.UnsupportedParameterError):
        assert forced.sent == []
    else:
        assert forced.sent != auto.sent


@each_provider
@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
def test_the_tool_loop_end_to_end(case: Case, streaming: bool) -> None:
    """Two parallel calls, one failing: both answers go back in order, the turn survives and the model replies."""
    bad = ("call_2", "get_weather", {"city": "Atlantis"})
    server = Server(
        case.wire.stream(["One moment. "], [LAGOS, bad]) if streaming else case.wire.reply("One moment. ", [LAGOS, bad]),
        case.wire.stream(["It is ", "31C."]) if streaming else case.wire.reply("It is 31C."),
    )
    loop = oq.ToolLoop(client(case, server), [get_weather])
    result = loop.stream("Weather?").collect() if streaming else loop.run("Weather?")

    assert result.text == "It is 31C." and result.finished
    assert [e.is_error for e in result.executions] == [False, True]
    assert (result.usage.input_tokens, result.usage.output_tokens) == (24, 10)

    first, second = case.wire.tool_results(server.sent[1])
    assert "Lagos: 31C" in first and "no such city" in second


# ------------------------------------------------------------------ streaming
@each_provider
async def test_a_text_stream_has_the_standard_shape(case: Case) -> None:
    stream = client(case, Server(case.wire.stream(["Hel", "lo"]))).astream("hi")
    events = [event async for event in stream]

    assert isinstance(events[0], oq.events.StreamStart) and isinstance(events[-1], oq.events.StreamEnd)
    assert "".join(e.text for e in events if isinstance(e, oq.TextDelta)) == "Hello" == stream.response.text
    assert (stream.response.usage.input_tokens, stream.response.usage.output_tokens) == (12, 5)


@each_provider
def test_streamed_tool_calls_are_assembled(case: Case) -> None:
    r = client(case, Server(case.wire.stream(calls=[LAGOS, ACCRA]))).stream("w", tools=[get_weather]).collect()

    assert [(c.name, c.arguments) for c in r.tool_calls] == [LAGOS[1:], ACCRA[1:]] and r.finish_reason == "tool_calls"


@each_provider
def test_a_stream_that_is_cut_off_is_an_error_with_the_partial_text(case: Case) -> None:
    """Half an answer must never look like a whole one."""
    with pytest.raises(oq.errors.StreamInterruptedError) as info:
        client(case, Server(case.wire.stream(["Hel", "lo"], finish=False))).stream("hi").collect()

    assert info.value.partial_text == "Hello"


# --------------------------------------------------------------------- errors
@each_provider
@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize(
    ("status", "message", "error", "retryable"),
    [
        (400, "bad parameter", oq.errors.InvalidRequestError, False),
        (401, "bad key", oq.errors.AuthenticationError, False),
        (404, "no such model", oq.errors.ModelNotFoundError, False),
        (429, "slow down", oq.errors.RateLimitError, True),
        (500, "oops", oq.errors.ProviderServerError, True),
    ],
)
def test_http_errors_become_our_errors(
    case: Case, streaming: bool, status: int, message: str, error: type[oq.ProviderError], retryable: bool
) -> None:
    llm = client(case, Server(httpx2.Response(status, json=case.wire.error(status, message), headers={"retry-after": "7"})))

    with pytest.raises(error) as info:
        if streaming:
            llm.stream("hi").collect()
        else:
            llm.chat("hi")

    assert info.value.retryable is retryable and info.value.status_code == status and message in str(info.value)
    assert "test-key-123" not in f"{info.value!r} {info.value} {info.value.to_dict()}"

    if status == 429:
        assert info.value.retry_after == 7


@each_provider
def test_network_failures_become_our_errors(case: Case) -> None:
    for raised, expected in ((httpx2.ReadTimeout("slow"), oq.errors.ProviderTimeoutError), (httpx2.ConnectError("down"), oq.errors.ProviderConnectionError)):
        with pytest.raises(expected) as info:
            client(case, Server(raised)).chat("hi")

        assert info.value.retryable


@each_provider
def test_a_reply_that_is_not_json_is_our_error(case: Case) -> None:
    with pytest.raises(oq.ProviderError):
        client(case, Server(httpx2.Response(200, text="<html>gateway</html>"))).chat("hi")
