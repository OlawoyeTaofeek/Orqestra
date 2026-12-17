"""Live smoke test: the chat features that matter, against a real provider with your own key.

    uv run python scripts/live_smoke.py
    SMOKE_MODEL=openai:gpt-4o-mini uv run python scripts/live_smoke.py
    SMOKE_MODEL=anthropic:claude-haiku-5-5 uv run python scripts/live_smoke.py    # needs ANTHROPIC_API_KEY
    SMOKE_MODEL=openai:gpt-5.4-mini uv run python scripts/live_smoke.py           # OpenAI Responses API; needs OPENAI_API_KEY
    SMOKE_MODEL=gemini:gemini-3.8-flash uv run python scripts/live_smoke.py       # needs GEMINI_API_KEY (or GOOGLE_API_KEY)
    SMOKE_VISION_MODEL=openai:gpt-4o-mini uv run python scripts/live_smoke.py     # also runs the image check

Environment
    SMOKE_MODEL             model to test (default: together:deepseek-ai/DeepSeek-V4.1-Flash); needs that provider's key
    SMOKE_VISION_MODEL      a model that can read images; the image check is skipped without it
    SMOKE_REASONING_OFF     "1" (default) sends Together's reasoning switch off; "0" leaves the model's default

Each check prints PASS, FAIL or WARN with the reason. WARN means the call worked but the model did not follow an
instruction (models are not deterministic), FAIL means Orqestra or the provider connection misbehaved.
The exit code is 1 if anything FAILED.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import orqestra as oq

MODEL = os.getenv("SMOKE_MODEL", "together:deepseek-ai/DeepSeek-V4.1-Flash")
VISION_MODEL = os.getenv("SMOKE_VISION_MODEL", "")
REASONING_OFF = os.getenv("SMOKE_REASONING_OFF", "1") == "1"
PROVIDER = MODEL.split(":", 1)[0]
IMAGE_URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png"

WEATHER_TOOL: dict[str, Any] = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}


class Warn(Exception):
    """The call worked, but the model did not do what it was asked."""


class Skip(Exception):
    pass


def options() -> dict[str, Any]:
    """Model options: a roomy token limit, and Together's reasoning switch off unless asked otherwise."""
    found: dict[str, Any] = {"max_tokens": 2048}

    if PROVIDER == "together" and REASONING_OFF:
        found["provider_options"] = {"together": {"reasoning": {"enabled": False}}}

    return found


def make_llm(model: str = MODEL, **kw: Any) -> oq.LLM:
    return oq.LLM(models=oq.Model(model, **{**options(), **kw}), retry=oq.Retry(max_attempts=2))


RESULTS: list[tuple[str, str, str]] = []
CHECKS: list[tuple[str, Callable[[], str | None]]] = []


def check(name: str) -> Callable[[Callable[[], str | None]], Callable[[], str | None]]:
    """Register a check; ``main`` runs them in order."""

    def register(fn: Callable[[], str | None]) -> Callable[[], str | None]:
        CHECKS.append((name, fn))

        return fn

    return register


def run_check(name: str, fn: Callable[[], str | None]) -> None:
    started = time.perf_counter()
    status, detail = "PASS", ""

    try:
        detail = fn() or ""
    except Warn as exc:
        status, detail = "WARN", str(exc)
    except Skip as exc:
        status, detail = "SKIP", str(exc)
    except Exception as exc:  # noqa: BLE001 - a smoke test reports every failure and keeps going
        status, detail = "FAIL", f"{type(exc).__name__}: {exc}"

    RESULTS.append((status, name, detail))
    print(f"{status:<5} {name:<44} {time.perf_counter() - started:5.1f}s  {detail}")


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def expect_model_said(text: str, word: str) -> None:
    if word.lower() not in text.lower():
        raise Warn(f"expected '{word}' in the reply, got: {text[:80]!r}")


# =============================================================================
@check("plain chat returns text, usage and cost")
def plain_chat() -> str:
    r = make_llm().chat("Say hello in five words.")

    expect(bool(r.text.strip()), f"empty reply (finish_reason={r.finish_reason}, output_tokens={r.usage.output_tokens})")
    expect(r.usage.input_tokens > 0 and r.usage.output_tokens > 0, f"no token usage: {r.usage}")
    expect(r.attempts[0].ok, "first attempt not recorded as successful")

    return f"{r.usage.input_tokens} in / {r.usage.output_tokens} out, ${r.cost_usd}"


@check("message shapes: string, tuple, dict, objects")
def message_shapes() -> str:
    llm = make_llm()
    shapes: list[Any] = [
        "Reply with only the word pong.",
        ("user", "Reply with only the word pong."),
        {"role": "user", "content": "Reply with only the word pong."},
        [oq.user("Reply with only the word pong.")],
    ]

    for shape in shapes:
        expect_model_said(llm.chat(shape).text, "pong")

    return f"{len(shapes)} shapes"


@check("system prompt is obeyed (system= and system message)")
def system_prompt() -> str:
    llm = make_llm()
    rule = "You always answer with the single word BANANA, whatever the question."
    expect_model_said(llm.chat("What is 2+2?", system=rule).text, "banana")
    expect_model_said(llm.chat([oq.system(rule), oq.user("What is the capital of France?")]).text, "banana")

    return "both forms"


@check("multi-turn: literal history list remembers")
def multi_turn_list() -> str:
    llm = make_llm()
    history: list[dict[str, Any]] = [{"role": "user", "content": "My name is Ola. Just say OK."}]
    history.append({"role": "assistant", "content": llm.chat(history).text or "OK"})
    history.append({"role": "user", "content": "What is my name? Answer with the name only."})
    expect_model_said(llm.chat(history).text, "ola")

    return f"{len(history)} messages sent"


@check("multi-turn: response.as_message() loop (3 turns)")
def multi_turn_as_message() -> str:
    llm = make_llm()
    history: list[Any] = []

    for line in ("Remember the number 7319. Say OK.", "Add 1 to the number I told you. Answer with only the result.", "Thanks!"):
        history.append(oq.user(line))
        reply = llm.chat(history)
        history.append(reply.as_message())

        if line.startswith("Add 1"):
            expect_model_said(reply.text, "7320")

    expect(len(history) == 6, f"history has {len(history)} messages")

    return "history kept in a list"


@check("streaming: events, text equals the final response")
def streaming() -> str:
    stream = make_llm().stream("Count from 1 to 5 in words.")
    pieces: list[str] = []
    first: float | None = None
    started = time.perf_counter()

    for event in stream:
        if event.type == "text.delta":
            first = first or time.perf_counter() - started
            pieces.append(event.text)

    streamed = "".join(pieces)
    expect(bool(streamed.strip()), "stream produced no text")
    expect(streamed == stream.response.text, "streamed text differs from stream.response.text")
    expect(stream.response.usage.output_tokens > 0, "stream reported no usage")

    return f"{len(pieces)} chunks, first text after {first:.2f}s" if first else f"{len(pieces)} chunks"


@check("max_tokens is respected and reported")
def max_tokens() -> str:
    r = make_llm(max_tokens=16).chat("Write a 500 word essay about the history of Lagos.")

    expect(r.finish_reason == "length", f"finish_reason is {r.finish_reason}, expected 'length'")
    expect(r.usage.output_tokens <= 16, f"{r.usage.output_tokens} output tokens for max_tokens=16")

    return f"{r.usage.output_tokens} tokens, finish_reason=length"


@check("reasoning switch (Together reasoning.enabled=false)")
def reasoning_switch() -> str:
    if PROVIDER != "together" or not REASONING_OFF:
        raise Skip("only for Together with SMOKE_REASONING_OFF=1")

    r = make_llm().chat("What is 17 * 23?")

    if r.usage.reasoning_tokens:
        raise Warn(f"model still used {r.usage.reasoning_tokens} reasoning tokens; it may ignore reasoning.enabled=false")

    return "0 reasoning tokens"


@check("anthropic: effort sets thinking, signature survives a tool round trip")
def anthropic_thinking() -> str:
    if PROVIDER != "anthropic":
        raise Skip("only for anthropic: models")

    llm = make_llm(reasoning="low")
    history: list[Any] = [oq.user("What is the weather in Lagos? Use the tool.")]

    for _step in range(4):
        reply = llm.chat(history, tools=[WEATHER_TOOL])
        history.append(reply.as_message())

        if not reply.tool_calls:
            expect_model_said(reply.text, "31")

            return f"{reply.usage.reasoning_tokens} thinking tokens, {len(history)} messages"

        for call in reply.tool_calls:
            history.append(call.respond({"city": call.arguments.get("city"), "temp_c": 31}))

    raise AssertionError("no final answer after 4 steps")


@check("anthropic: reasoning off (or a clear refusal where the model always thinks)")
def anthropic_reasoning_off() -> str:
    if PROVIDER != "anthropic":
        raise Skip("only for anthropic: models")

    try:
        r = make_llm(reasoning="off").chat("What is 17 * 23?")
    except oq.errors.UnsupportedParameterError as exc:
        raise Skip(f"this model cannot turn thinking off: {exc}") from exc

    expect(bool(r.text.strip()), "empty reply with thinking off")

    return f"{r.usage.reasoning_tokens} thinking tokens"


@check("anthropic: prompt cache is written then read")
def anthropic_cache() -> str:
    if PROVIDER != "anthropic":
        raise Skip("only for anthropic: models")

    filler = " ".join(f"Fact {i}: Lagos is a coastal city in Nigeria." for i in range(900))
    message = oq.user([oq.messages.TextPart(text=filler, cache_control=oq.messages.CacheControl()), oq.messages.TextPart(text="Say OK.")])
    first = make_llm().chat([message])
    second = make_llm().chat([message])

    if first.usage.cache_write_tokens == 0 and second.usage.cached_input_tokens == 0:
        raise Warn("no cache activity; the prompt may be under this model's minimum cacheable size")

    expect(second.usage.cached_input_tokens > 0, f"second call read nothing from the cache: {second.usage}")

    return f"wrote {first.usage.cache_write_tokens}, read {second.usage.cached_input_tokens}"


@check("openai: reasoning item survives a tool round trip (Responses API)")
def openai_reasoning_replay() -> str:
    if PROVIDER != "openai":
        raise Skip("only for openai: models")

    llm = make_llm(reasoning="low")
    history: list[Any] = [oq.user("What is the weather in Lagos? Use the tool.")]

    try:
        for _step in range(4):
            reply = llm.chat(history, tools=[WEATHER_TOOL])
            history.append(reply.as_message())

            if not reply.tool_calls:
                expect_model_said(reply.text, "31")

                return f"{reply.usage.reasoning_tokens} reasoning tokens, {len(history)} messages"

            for call in reply.tool_calls:
                history.append(call.respond({"city": call.arguments.get("city"), "temp_c": 31}))
    except oq.errors.UnsupportedParameterError as exc:
        raise Skip(f"this model takes no reasoning setting: {exc}") from exc

    raise AssertionError("no final answer after 4 steps")


@check("gemini: thinking level, thought signature survives a tool round trip")
def gemini_thinking() -> str:
    if PROVIDER != "gemini":
        raise Skip("only for gemini: models")

    llm = make_llm(reasoning="low")
    history: list[Any] = [oq.user("What is the weather in Lagos? Use the tool.")]

    for _step in range(4):
        reply = llm.chat(history, tools=[WEATHER_TOOL])
        history.append(reply.as_message())

        if not reply.tool_calls:
            expect_model_said(reply.text, "31")

            return f"{reply.usage.reasoning_tokens} thinking tokens, {len(history)} messages"

        for call in reply.tool_calls:
            history.append(call.respond({"city": call.arguments.get("city"), "temp_c": 31}))

    raise AssertionError("no final answer after 4 steps")


@check("gemini: JSON schema answer, and thinking off (or a clear refusal)")
def gemini_structured_and_off() -> str:
    if PROVIDER != "gemini":
        raise Skip("only for gemini: models")

    schema = {
        "type": "object",
        "properties": {"sentiment": {"type": "string", "enum": ["positive", "neutral", "negative"]}},
        "required": ["sentiment"],
    }
    r = make_llm().chat("Sentiment of: I loved the movie!", response_format=schema)
    expect(isinstance(r.parsed, dict) and r.parsed.get("sentiment") == "positive", f"unexpected answer: {r.text!r}")

    try:
        off = make_llm(reasoning="off").chat("What is 17 * 23?")
    except oq.errors.UnsupportedParameterError as exc:
        return f"schema ok; thinking cannot be turned off here: {exc}"

    return f"schema ok; {off.usage.reasoning_tokens} thinking tokens with reasoning off"


@check("tool calling: call, local tool, result, final answer")
def tool_calling() -> str:
    llm = make_llm()
    history: list[Any] = [oq.user("What is the weather in Lagos? Use the tool.")]

    for _step in range(4):
        reply = llm.chat(history, tools=[WEATHER_TOOL])
        history.append(reply.as_message())

        if not reply.tool_calls:
            expect_model_said(reply.text, "31")

            return f"{_step} tool round(s)"

        for call in reply.tool_calls:
            expect(call.name == "get_weather", f"unexpected tool {call.name}")
            history.append(call.respond({"city": call.arguments.get("city"), "temp_c": 31, "sky": "sunny"}))

    raise AssertionError("no final answer after 4 steps")


@check("fallback: a dead first model, the second answers")
def fallback() -> str:
    llm = oq.LLM(
        models=[
            oq.Model(MODEL, id="dead", base_url="http://127.0.0.1:9", **options()),
            oq.Model(MODEL, id="live", **options()),
        ],
        routing=oq.Routing(strategy="priority"),
        retry=oq.Retry(max_attempts=1),
        fallback=oq.Fallback(order="priority", cooldown=60),
    )
    r = llm.chat("Say hello in five words.")

    expect(bool(r.text.strip()), "no text from the fallback model")
    expect([a.kind for a in r.attempts] == ["primary", "fallback"], f"attempts were {[a.kind for a in r.attempts]}")
    expect(r.routing is not None and r.routing.chain == ["dead", "live"], f"routing chain: {r.routing and r.routing.chain}")

    return f"answered by '{r.routing.chain[-1]}' after 1 failure" if r.routing else ""


@check("YAML: the same models loaded from a file")
def yaml_config() -> str:
    extra = ""

    if PROVIDER == "together" and REASONING_OFF:
        extra = "      provider_options:\n        together:\n          reasoning:\n            enabled: false\n"

    text = f"llm:\n  max_tokens: 2048\n  models:\n    - id: main\n      model: {MODEL}\n{extra}  retry:\n    max_attempts: 2\n"

    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "llm.yml"
        file.write_text(text, encoding="utf-8")
        settings = oq.load_settings(file, search=False)
        r = oq.LLM(settings=settings).chat("Say hello in five words.")

    expect(bool(r.text.strip()), "empty reply from a YAML-configured model")

    return f"models from YAML: {[m.id for m in settings.llm.models]}"


@check("trace data: routing reason, model, attempts")
def trace_data() -> str:
    r = make_llm().chat("hi")

    expect(r.routing is not None and bool(r.routing.reason), "no routing decision recorded")
    expect(bool(r.model) and bool(r.request_id), "response lacks model or request id")

    return f"model={r.model}, reason={r.routing.reason if r.routing else ''}"


@check("image input (needs SMOKE_VISION_MODEL)")
def image_input() -> str:
    if not VISION_MODEL:
        raise Skip("set SMOKE_VISION_MODEL to a vision-capable model")

    r = make_llm(VISION_MODEL).chat([oq.user("Describe this image in one sentence.", oq.ImagePart.from_url(IMAGE_URL))])
    expect(bool(r.text.strip()), "empty description")

    return r.text[:70]


# =============================================================================
def main() -> int:
    for name, fn in CHECKS:
        run_check(name, fn)

    failed = [row for row in RESULTS if row[0] == "FAIL"]
    warned = [row for row in RESULTS if row[0] == "WARN"]
    skipped = [row for row in RESULTS if row[0] == "SKIP"]
    ok = len(RESULTS) - len(failed) - len(warned) - len(skipped)
    print(f"\n{ok} ok, {len(warned)} warning(s), {len(skipped)} skipped, {len(failed)} failed  (model: {MODEL})")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
