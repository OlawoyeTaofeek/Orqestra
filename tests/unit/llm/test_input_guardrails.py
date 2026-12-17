"""An input guardrail on a client must see user text on every path to the model, or private data leaks silently."""

from __future__ import annotations

import re
from typing import Any

import pytest

import orqestra as oq
from orqestra.testing import FakeProvider, Reply

BVN = "22123456789"


class HideBvn:
    name = "hide-bvn"

    def __init__(self) -> None:
        self.checked: list[str] = []

    async def check(self, content: str, *, stage: str) -> oq.GuardrailResult:
        self.checked.append(content)

        if "forbidden" in content:
            return oq.GuardrailResult(action="block", reason="not allowed")

        cleaned = re.sub(r"\b\d{11}\b", "[BVN]", content)

        return oq.GuardrailResult(action="redact", content=cleaned) if cleaned != content else oq.GuardrailResult()


def build(*replies: Any, **options: Any) -> tuple[oq.LLM, FakeProvider, HideBvn]:
    guard, hooks, fake = HideBvn(), oq.HookManager(), FakeProvider(list(replies) or ["ok"])
    hooks.add_guardrail(guard, stages=["input"])

    return oq.LLM("fake:m", providers={"fake": fake}, settings=oq.Settings(), hooks=hooks, clock=oq.testing.FakeClock(), **options), fake, guard


def sent(fake: FakeProvider) -> str:
    return str([[m.to_dict(mode="json") for m in request.messages] for request in fake.requests])


def ask(llm: oq.LLM, how: str, prompt: Any, **options: Any) -> oq.ChatResponse:
    return llm.stream(prompt, **options).collect() if how == "stream" else llm.chat(prompt, **options)


both = pytest.mark.parametrize("how", ["chat", "stream"])


@both
@pytest.mark.parametrize("prompt", [f"my BVN is {BVN}", [oq.system("rules"), oq.user(f"my BVN is {BVN}")]], ids=["text", "messages"])
def test_a_redaction_reaches_a_plain_call(how: str, prompt: Any) -> None:
    llm, fake, _ = build()
    ask(llm, how, prompt)

    assert BVN not in sent(fake) and "my BVN is [BVN]" in sent(fake)


@both
def test_a_block_stops_a_plain_call_before_the_model(how: str) -> None:
    llm, fake, _ = build()

    with pytest.raises(oq.errors.GuardrailViolationError):
        ask(llm, how, "forbidden")

    assert fake.calls == 0


@both
def test_older_user_messages_are_cleaned_too(how: str) -> None:
    llm, fake, _ = build()
    ask(llm, how, [oq.user(f"BVN {BVN}"), oq.assistant("thanks"), oq.user("what next?")])

    assert BVN not in sent(fake)


def test_every_model_of_a_fallback_chain_gets_the_clean_text() -> None:
    guard, hooks = HideBvn(), oq.HookManager()
    hooks.add_guardrail(guard, stages=["input"])
    first, second = FakeProvider([oq.errors.AuthenticationError("bad key")], name="a"), FakeProvider(["ok"], name="b")
    llm = oq.LLM(models=["a:m", "b:m"], providers={"a": first, "b": second}, settings=oq.Settings(), hooks=hooks)
    llm.chat(f"BVN {BVN}")

    assert first.calls == second.calls == 1
    assert BVN not in sent(first) + sent(second)
    assert guard.checked == [f"BVN {BVN}"]


def test_a_picture_next_to_redacted_text_is_kept() -> None:
    llm, fake, _ = build()
    picture = oq.ImagePart.from_bytes(b"\x89PNG demo", media_type="image/png")
    llm.chat([oq.user(f"BVN {BVN}", picture)])
    message = fake.requests[0].messages[0]

    assert message.text == "BVN [BVN]"
    assert [type(part).__name__ for part in message.content] == ["TextPart", "ImagePart"]


@both
def test_a_tool_loop_checks_each_message_once_and_never_sends_the_secret(how: str) -> None:
    @oq.tool
    def echo() -> str:
        """Echo."""
        return "x"

    llm, fake, guard = build(Reply.tool("echo"), "done")
    loop = oq.ToolLoop(llm, [echo])
    history = [oq.user(f"old {BVN}"), oq.assistant("ok"), oq.user(f"new {BVN}")]
    result = loop.stream(history).collect() if how == "stream" else loop.run(history)

    assert result.finished and fake.calls == 2 and BVN not in sent(fake)
    assert sorted(guard.checked) == [f"new {BVN}", f"old {BVN}"]


def test_the_secret_is_not_in_the_events_either() -> None:
    llm, _, _ = build(Reply("done"))
    events: list[Any] = []
    llm.bus.subscribe(events.append)
    oq.ToolLoop(llm, []).run(f"BVN {BVN}")

    assert BVN not in str([oq.events.event_to_dict(event) for event in events])


def test_the_verdict_is_announced_once_per_run() -> None:
    llm, _, _ = build()
    seen: list[str] = []
    llm.bus.subscribe(lambda event: seen.append(event.type))
    llm.chat(f"BVN {BVN}")

    assert seen.count("guardrail.triggered") == 1
