"""oq.Agent: running, typed input and output, guardrails, handoffs, agents as tools, limits, streaming and batches."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

import pytest
from pydantic import BaseModel

import orqestra as oq
from orqestra.errors import (
    BudgetExceededError,
    ConfigurationError,
    FeatureNotBuiltError,
    GuardrailViolationError,
    HandoffError,
    MaxIterationsExceededError,
    ToolDefinitionError,
    ToolFatalError,
)
from orqestra.events import GuardrailTriggered, HandoffOccurred, RunCompleted, RunStarted, TextDelta
from orqestra.messages import validate_conversation
from orqestra.testing import FakeClock, FakeProvider, Reply
from orqestra.tools import ToolExecution


def fake_llm(*replies: Any, priced: bool = False, clock: bool = True) -> tuple[oq.LLM, FakeProvider]:
    prices = oq.catalog.Price(input=0.001, output=1000.0) if priced else None  # $0.001 an output token
    fake = FakeProvider(replies, prices=prices) if prices else FakeProvider(replies)
    options: dict[str, Any] = {"clock": FakeClock()} if clock else {}

    return oq.LLM("fake:m", settings=oq.Settings(), providers={"fake": fake}, **options), fake


def costly(order_id: str) -> Reply:
    """A tool call that costs $0.01 (10 output tokens), the worst case of max_tokens=10."""
    return Reply(tool_calls=[oq.ToolCall(name="find_order", arguments={"order_id": order_id})], usage=oq.Usage(input_tokens=1, output_tokens=10))


def system_of(fake: FakeProvider, index: int) -> str:
    messages = fake.requests[index].messages

    return messages[0].text if messages and messages[0].role == "system" else ""


@oq.tool
def find_order(order_id: str) -> str:
    """Look up an order."""
    return {"ORD-1": "in transit", "ORD-2": "delivered"}.get(order_id, "no such order")


class Ticket(BaseModel):
    topic: str
    urgent: bool


class Case(BaseModel):
    order_id: str
    amount: int


# ============================================================================
# RUNNING
# ============================================================================


def test_an_agent_uses_its_tools_and_answers() -> None:
    llm, fake = fake_llm(Reply.tool("find_order", order_id="ORD-1"), "It is in transit.")
    agent = oq.Agent(llm, name="support", instructions="Help customers.", tools=[find_order])

    result = agent.run("Where is ORD-1?")

    assert result.output == result.text == "It is in transit."
    assert result.finished and result.stop_reason == "final" and result.path == ("support",)
    assert [e.result.content for e in result.executions] == ["in transit"]
    assert system_of(fake, 0) == "Help customers."
    assert [m.role for m in result.messages] == ["user", "assistant", "tool", "assistant"]  # no system prompt kept
    validate_conversation(result.messages)


async def test_await_agent_is_the_same_as_arun() -> None:
    llm, _ = fake_llm("hello")

    assert (await oq.Agent(llm)("hi")).text == "hello"
    assert (await oq.Agent(fake_llm("hey")[0]).ainvoke("hi")).text == "hey"


def test_invoke_is_the_same_as_run() -> None:
    assert oq.Agent(fake_llm("hi there")[0]).invoke("hi").output == "hi there"


def test_a_typed_answer_is_validated_into_the_output_type() -> None:
    llm, _ = fake_llm(json.dumps({"topic": "refund", "urgent": True}))
    agent = oq.Agent(llm, output_type=Ticket)

    result = agent.run("Refund me now!")

    assert isinstance(result.output, Ticket) and result.output.urgent
    assert json.loads(result.text) == {"topic": "refund", "urgent": True}
    assert result.to_dict()["output"] == {"topic": "refund", "urgent": True}
    json.loads(result.to_json())


def test_an_answer_that_does_not_fit_the_type_is_shown_back_once_and_fixed() -> None:
    llm, fake = fake_llm(Reply.tool("find_order", order_id="ORD-1"), "It is a refund and urgent.", json.dumps({"topic": "refund", "urgent": True}))
    agent = oq.Agent(llm, output_type=Ticket, tools=[find_order])

    result = agent.run("Refund ORD-1 now!")

    assert result.output == Ticket(topic="refund", urgent=True) and len(result.steps) == 3
    assert "does not fit the required format" in fake.requests[2].messages[-1].text
    validate_conversation(result.messages)


def test_an_answer_that_never_fits_the_type_raises_after_the_retries() -> None:
    from orqestra.errors import StructuredOutputError

    with pytest.raises(StructuredOutputError) as caught:
        oq.Agent(fake_llm("not json", "still not json")[0], output_type=Ticket).run("go")

    assert caught.value.response is not None and caught.value.text == "still not json"

    with pytest.raises(StructuredOutputError):
        oq.Agent(fake_llm("not json", json.dumps({"topic": "x", "urgent": False}))[0], output_type=Ticket, output_retries=0).run("go")


def test_typed_input_is_validated_and_sent_as_json() -> None:
    llm, fake = fake_llm("noted")
    agent = oq.Agent(llm, input_type=Case)

    agent.run({"order_id": "ORD-1", "amount": 500})
    agent.run(Case(order_id="ORD-2", amount=9))

    assert json.loads(fake.requests[0].messages[-1].text) == {"order_id": "ORD-1", "amount": 500}
    assert json.loads(fake.requests[1].messages[-1].text) == {"order_id": "ORD-2", "amount": 9}


def test_instructions_can_be_a_function_of_the_run_sync_or_async() -> None:
    llm, fake = fake_llm("a", "b", "c")

    async def later(ctx: oq.RunContext) -> str:
        return f"Async for {ctx.deps}."

    oq.Agent(llm, instructions=lambda ctx: f"Help {ctx.deps['name']}.").run("hi", deps={"name": "Amaka"})
    oq.Agent(llm, instructions=later).run("hi", deps="Bola")
    oq.Agent(llm, instructions=lambda: "No context needed.").run("hi")

    assert [system_of(fake, i) for i in range(3)] == ["Help Amaka.", "Async for Bola.", "No context needed."]


def test_deps_reach_every_tool_and_are_never_sent_to_the_model() -> None:
    seen: list[Any] = []

    @oq.tool
    def whoami(ctx: oq.ToolContext) -> str:
        """Who is asking."""
        seen.append(ctx.deps)
        return "a customer"

    llm, fake = fake_llm(Reply.tool("whoami"), "done")
    oq.Agent(llm, tools=[whoami]).run("who am I?", deps={"secret_db_handle": "conn-1"})

    assert seen == [{"secret_db_handle": "conn-1"}]
    assert "conn-1" not in json.dumps([m.text for r in fake.requests for m in r.messages])


def test_model_settings_apply_to_every_call_and_a_run_can_override_them() -> None:
    llm, fake = fake_llm("a", "b")
    agent = oq.Agent(llm, model_settings={"temperature": 0.1, "max_tokens": 50})

    agent.run("hi")
    agent.run("hi", temperature=0.9)

    assert (fake.requests[0].temperature, fake.requests[0].max_tokens) == (0.1, 50)
    assert (fake.requests[1].temperature, fake.requests[1].max_tokens) == (0.9, 50)


@pytest.mark.parametrize("setting", ["tools", "response_format", "system", "stream"])
def test_settings_the_agent_owns_are_refused(setting: str) -> None:
    with pytest.raises(ValueError, match=setting):
        oq.Agent(fake_llm()[0], model_settings={setting: 1})

    with pytest.raises(TypeError, match=setting):
        options: dict[str, Any] = {setting: 1}
        oq.Agent(fake_llm()[0]).run("hi", **options)


def test_a_reserved_argument_fails_loudly_instead_of_being_ignored() -> None:
    with pytest.raises(FeatureNotBuiltError, match="Stage 4") as caught:
        oq.Agent(fake_llm()[0], checkpointer=object())

    assert caught.value.feature == "checkpointer"


def test_an_agent_without_a_model_says_how_to_fix_it() -> None:
    with pytest.raises(ConfigurationError, match="has no model"):
        oq.Agent(name="lonely").run("hi")


@pytest.mark.parametrize(
    "bad", [{"max_rounds": 0}, {"max_visits": 0}, {"max_handoffs": -1}, {"max_cost_usd": 0}, {"on_limit": "ignore"}, {"name": " "}, {"output_retries": -1}]
)
def test_bad_limits_are_refused_when_the_agent_is_built(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        oq.Agent(fake_llm()[0], **bad)


def test_a_tool_that_ends_the_run_gives_the_answer() -> None:
    @oq.tool(ends_run=True)
    def final_answer(answer: str) -> str:
        """Give the final answer."""
        return answer.upper()

    llm, fake = fake_llm(Reply.tool("final_answer", answer="nairobi"), "never asked")
    result = oq.Agent(llm, tools=[final_answer]).run("Capital of Kenya?")

    assert result.stop_reason == "tool" and result.finished and result.output == "NAIROBI"
    assert len(fake.requests) == 1
    validate_conversation(result.messages)


def test_a_failed_call_to_a_tool_that_ends_the_run_does_not_end_it() -> None:
    @oq.tool(ends_run=True)
    def final_answer(score: int) -> str:
        """Give the score."""
        return str(score)

    llm, _ = fake_llm(Reply.tool("final_answer", score="lots"), Reply.tool("final_answer", score=7))
    result = oq.Agent(llm, tools=[final_answer]).run("score?")

    assert result.output == "7" and len(result.steps) == 2 and result.executions[0].is_error


def test_the_round_limit_raises_or_returns_the_partial_result() -> None:
    script = [Reply.tool("find_order", order_id=f"ORD-{i}") for i in range(5)]

    with pytest.raises(MaxIterationsExceededError):
        oq.Agent(fake_llm(*script)[0], tools=[find_order], max_rounds=2).run("go")

    result = oq.Agent(fake_llm(*script)[0], tools=[find_order], max_rounds=2, on_limit="return").run("go")
    assert result.stop_reason == "max_steps" and not result.finished and len(result.steps) == 2
    validate_conversation(result.messages)


def test_the_cost_limit_covers_the_whole_run_and_is_never_exceeded() -> None:
    script = [costly(f"ORD-{i}") for i in range(5)]

    with pytest.raises(BudgetExceededError):
        oq.Agent(fake_llm(*script, priced=True)[0], tools=[find_order], max_cost_usd=0.025).run("go", max_tokens=10)

    result = oq.Agent(fake_llm(*script, priced=True)[0], tools=[find_order], max_cost_usd=0.025, on_limit="return").run("go", max_tokens=10)
    assert result.stop_reason == "budget" and result.cost_usd == pytest.approx(0.02)  # a third call could reach $0.03


def test_run_events_are_emitted_once_per_run() -> None:
    llm, _ = fake_llm("hi")
    seen: list[Any] = []
    llm.bus.subscribe(seen.append)

    oq.Agent(llm, name="greeter").run("hello")

    starts = [e for e in seen if isinstance(e, RunStarted)]
    ends = [e for e in seen if isinstance(e, RunCompleted)]
    assert len(starts) == len(ends) == 1 and starts[0].name == "greeter" and starts[0].kind == "agent"
    assert all(e.agent == "greeter" for e in seen)


# ============================================================================
# GUARDRAILS
# ============================================================================


class NoBvn:
    name = "no-bvn"

    async def check(self, content: str, *, stage: str) -> oq.GuardrailResult:
        import re

        cleaned = re.sub(r"\b\d{11}\b", "[BVN]", content)

        return oq.GuardrailResult.redact(cleaned, "BVN") if cleaned != content else oq.GuardrailResult.ok()


class NoRefundTalk:
    name = "no-refunds"

    async def check(self, content: str, *, stage: str) -> oq.GuardrailResult:
        return oq.GuardrailResult.block("refunds are handled by people") if "refund" in content.lower() else oq.GuardrailResult.ok()


def test_an_input_guardrail_redacts_before_the_model_and_the_session_see_it() -> None:
    llm, fake = fake_llm("noted")
    agent = oq.Agent(llm, input_guardrails=[NoBvn()])
    events: list[Any] = []
    llm.bus.subscribe(events.append)

    result = agent.run("My BVN is 22123456789", session="s1")

    assert fake.requests[0].messages[-1].text == "My BVN is [BVN]"
    assert "22123456789" not in json.dumps([m.text for m in result.messages])
    assert any(isinstance(e, GuardrailTriggered) and e.action == "redact" for e in events)
    started = next(e for e in events if isinstance(e, RunStarted))
    assert started.input_preview is None  # the raw input is not announced when a guardrail may remove data


def test_an_input_guardrail_block_stops_the_run_before_any_model_call() -> None:
    llm, fake = fake_llm("never")

    with pytest.raises(GuardrailViolationError, match="refunds are handled by people") as caught:
        oq.Agent(llm, input_guardrails=[NoRefundTalk()]).run("I want a refund")

    assert caught.value.guardrail == "no-refunds" and caught.value.stage == "input" and fake.requests == []


def test_an_output_guardrail_checks_the_answer_before_it_is_returned_or_stored() -> None:
    with pytest.raises(GuardrailViolationError):
        oq.Agent(fake_llm("Sure, here is your refund")[0], output_guardrails=[NoRefundTalk()]).run("hi")

    store = oq.stores.InMemorySessionStore()
    result = oq.Agent(fake_llm("Your BVN 22123456789 is linked")[0], output_guardrails=[NoBvn()], session_store=store).run("hi", session="s")

    assert result.output == "Your BVN [BVN] is linked"
    record = asyncio.run(store.load("s"))
    assert record.messages[-1].text == "Your BVN [BVN] is linked"


# ============================================================================
# HANDOFFS
# ============================================================================


def test_a_handoff_passes_the_conversation_to_the_specialist() -> None:
    llm, fake = fake_llm(Reply.tool("transfer_to_billing", reason="refund question"), Reply.tool("find_order", order_id="ORD-2"), "Refund on its way.")
    billing = oq.Agent(name="billing", description="Payments and refunds.", instructions="You are billing.", tools=[find_order])
    triage = oq.Agent(llm, name="triage", instructions="Route.", handoffs=[billing])
    events: list[Any] = []
    llm.bus.subscribe(events.append)

    result = triage.run("I want my money back for ORD-2")

    assert result.path == ("triage", "billing") and result.last_agent == "billing"
    assert result.handoffs[0].payload == {"reason": "refund question"} and result.output == "Refund on its way."
    assert [s.agent for s in result.steps] == ["triage", "billing", "billing"] and [s.index for s in result.steps] == [1, 2, 3]

    triage_tools = [t.name for t in fake.requests[0].tools]
    billing_tools = [t.name for t in fake.requests[1].tools]
    assert triage_tools == ["transfer_to_billing"] and billing_tools == ["find_order"]
    assert "Payments and refunds." in fake.requests[0].tools[0].description
    assert system_of(fake, 1).startswith("You are billing.") and "'triage' handed this conversation" in system_of(fake, 1)
    assert "refund question" in system_of(fake, 1)
    assert fake.requests[1].messages[1].text == "I want my money back for ORD-2"  # it saw the whole conversation

    handoffs = [e for e in events if isinstance(e, HandoffOccurred)]
    assert [(h.from_agent, h.to_agent) for h in handoffs] == [("triage", "billing")]
    validate_conversation(result.messages)


def test_a_specialist_with_its_own_model_uses_it() -> None:
    entry_llm, entry_fake = fake_llm(Reply.tool("transfer_to_expert"))
    expert_llm, expert_fake = fake_llm("expert answer")
    triage = oq.Agent(entry_llm, name="triage", handoffs=[oq.Agent(expert_llm, name="expert")])

    assert triage.run("hard question").output == "expert answer"
    assert len(entry_fake.requests) == 1 and len(expert_fake.requests) == 1


def test_a_typed_handoff_is_validated_and_a_bad_payload_goes_back_to_the_model() -> None:
    llm, fake = fake_llm(
        Reply.tool("transfer_to_refunds", order_id="ORD-1", amount="a lot"),
        Reply.tool("transfer_to_refunds", order_id="ORD-1", amount=500),
        "Refunded 500.",
    )
    refunds = oq.Agent(name="refunds", input_type=Case)
    triage = oq.Agent(llm, name="triage", handoffs=[refunds])

    result = triage.run("refund ORD-1")

    assert result.executions[0].is_error and "amount" in str(result.executions[0].result.content)
    assert result.handoffs[0].payload == Case(order_id="ORD-1", amount=500)
    schema = fake.requests[0].tools[0].parameters
    assert set(schema["properties"]) == {"order_id", "amount"}


def test_a_handoff_without_history_gives_only_the_payload() -> None:
    llm, fake = fake_llm(Reply.tool("case_desk", order_id="ORD-1", amount=5), "Case opened.")
    desk = oq.Agent(name="desk")
    triage = oq.Agent(llm, name="triage", handoffs=[oq.handoff(desk, tool_name="case_desk", input_type=Case, history="none")])

    result = triage.run("My secret story about ORD-1")

    assert [m.role for m in fake.requests[1].messages if m.role != "system"] == ["user"]
    assert json.loads(fake.requests[1].messages[-1].text) == {"order_id": "ORD-1", "amount": 5}
    assert result.output == "Case opened." and result.handoffs[0].history == "none"
    assert result.messages[0].text == "My secret story about ORD-1"  # the caller's conversation goes on
    validate_conversation(result.messages)


def test_a_specialist_may_hand_back_to_triage() -> None:
    llm, _ = fake_llm(Reply.tool("transfer_to_faq"), Reply.tool("transfer_to_triage"), "Back at triage.")
    triage = oq.Agent(llm, name="triage")
    faq = oq.Agent(name="faq", handoffs=[triage])
    triage.handoffs.append(faq)

    assert triage.run("hi").path == ("triage", "faq", "triage")


def test_agents_handing_work_back_and_forth_are_stopped() -> None:
    llm, _ = fake_llm(*[Reply.tool("transfer_to_b"), Reply.tool("transfer_to_a")] * 5)
    a = oq.Agent(llm, name="a")
    b = oq.Agent(name="b", handoffs=[a])
    a.handoffs.append(b)

    with pytest.raises(HandoffError) as caught:
        a.run("hi")

    assert caught.value.limit == "max_visits" and caught.value.path[:3] == ["a", "b", "a"]


def test_the_number_of_handoffs_is_limited() -> None:
    llm, _ = fake_llm(Reply.tool("transfer_to_b"), Reply.tool("transfer_to_c"))
    c = oq.Agent(name="c")
    b = oq.Agent(name="b", handoffs=[c])

    with pytest.raises(HandoffError, match="max_handoffs"):
        oq.Agent(llm, name="a", handoffs=[b], max_handoffs=1).run("hi")


def test_handoff_name_clashes_are_reported_when_the_agent_is_built() -> None:
    with pytest.raises(ToolDefinitionError, match="two handoffs"):
        oq.Agent(fake_llm()[0], handoffs=[oq.Agent(name="x"), oq.Agent(name="x")])

    @oq.tool
    def transfer_to_x() -> str:
        """Clash."""
        return ""

    with pytest.raises(ToolDefinitionError, match="same name as a tool"):
        oq.Agent(fake_llm("hi")[0], tools=[transfer_to_x], handoffs=[oq.Agent(name="x")]).run("hi")


# ============================================================================
# AGENTS AS TOOLS
# ============================================================================


def test_an_agent_as_a_tool_runs_on_its_own_conversation_and_answers_the_caller() -> None:
    llm, fake = fake_llm(Reply.tool("researcher", input="capital of Kenya"), "Nairobi.", "The capital is Nairobi.")
    researcher = oq.Agent(name="researcher", description="Looks things up.", instructions="Research.")
    boss = oq.Agent(llm, name="boss", tools=[researcher.as_tool()])

    result = boss.run("What is the capital of Kenya?")

    assert result.output == "The capital is Nairobi." and result.path == ("boss",)
    assert [m.text for m in fake.requests[1].messages] == ["Research.", "capital of Kenya"]  # isolated
    assert result.executions[0].result.content == "Nairobi."
    assert fake.requests[0].tools[0].description == "Looks things up."


def test_an_agent_listed_in_tools_becomes_a_tool() -> None:
    llm, _ = fake_llm(Reply.tool("helper", input="x"), "help", "done")

    assert oq.Agent(llm, tools=[oq.Agent(name="helper")]).run("go").executions[0].result.content == "help"


def test_a_typed_agent_tool_returns_json_and_its_cost_counts_for_the_caller() -> None:
    llm, _ = fake_llm(Reply.tool("classify", input="refund now"), json.dumps({"topic": "refund", "urgent": True}), "Filed.", priced=True)
    classify = oq.Agent(name="classify", output_type=Ticket)
    boss = oq.Agent(llm, name="boss", tools=[classify.as_tool()])
    ctx = llm.new_context()

    result = boss.run("help", context=ctx, max_tokens=20)

    assert json.loads(str(result.executions[0].result.content)) == {"topic": "refund", "urgent": True}
    own = sum(step.cost_usd or 0 for step in result.steps)
    assert result.cost_usd is not None and result.cost_usd > own  # the classifier's call is included
    assert ctx.usage.cost_usd == pytest.approx(result.cost_usd)


def test_a_failing_agent_tool_gives_the_caller_an_error_it_can_read() -> None:
    llm, _ = fake_llm(Reply.tool("looper", input="x"), Reply.tool("find_order", order_id="ORD-1"), Reply.tool("find_order", order_id="ORD-2"), "I could not get help.")
    looper = oq.Agent(name="looper", tools=[find_order], max_rounds=1)

    result = oq.Agent(llm, tools=[looper.as_tool()]).run("go")

    assert result.executions[0].is_error and result.output == "I could not get help."


def test_an_agent_tool_shares_the_callers_budget() -> None:
    llm, _ = fake_llm(Reply.tool("worker", input="x"), *[costly(f"ORD-{i}") for i in range(10)], priced=True)
    worker = oq.Agent(name="worker", tools=[find_order], max_rounds=10)

    with pytest.raises(BudgetExceededError):
        oq.Agent(llm, tools=[worker.as_tool()], max_cost_usd=0.03).run("go", max_tokens=10)


# ============================================================================
# SIDE EFFECTS
# ============================================================================


def test_a_failed_run_undoes_its_side_effects_when_asked() -> None:
    refunds: list[str] = []

    @oq.tool(side_effects=True, undo=lambda effect: refunds.append(effect.arguments["order_id"]))
    def charge(order_id: str) -> str:
        """Charge."""
        return "charged"

    @oq.tool
    def explode() -> str:
        """Fails for good."""
        raise ToolFatalError("the ledger is down")

    llm, _ = fake_llm(Reply.tool("charge", order_id="ORD-1"), Reply.tool("explode"))

    with pytest.raises(ToolFatalError) as caught:
        oq.Agent(llm, tools=[charge, explode], undo_on_failure=True).run("go")

    assert refunds == ["ORD-1"] and "Undone because the run failed: charge" in "".join(caught.value.__notes__)


def test_a_business_key_makes_an_action_happen_once_across_runs_of_one_agent() -> None:
    charges: list[str] = []

    @oq.tool(side_effects=True, idempotency_key=lambda a: f"invoice:{a['invoice']}")
    def pay(invoice: str) -> str:
        """Pay an invoice."""
        charges.append(invoice)
        return f"paid {invoice}"

    llm, _ = fake_llm(Reply.tool("pay", invoice="INV-7"), "paid", Reply.tool("pay", invoice="INV-7"), "paid again?")
    agent = oq.Agent(llm, tools=[pay])

    agent.run("pay INV-7")
    second = agent.run("pay INV-7 again")

    assert charges == ["INV-7"] and second.executions[0].cached


# ============================================================================
# STREAMING, BATCHES, TIMEOUTS
# ============================================================================


def test_a_stream_gives_text_tool_calls_and_handoffs_as_they_happen() -> None:
    llm, _ = fake_llm(Reply.tool("transfer_to_helper"), Reply.tool("find_order", order_id="ORD-1"), "All done here.")
    helper = oq.Agent(name="helper", tools=[find_order])
    stream = oq.Agent(llm, name="front", handoffs=[helper]).stream("go")

    items = list(stream)

    order = [i.call.name if isinstance(i, ToolExecution) else type(i).__name__ for i in items if isinstance(i, (ToolExecution, HandoffOccurred))]
    assert order == ["transfer_to_helper", "HandoffOccurred", "find_order"]
    assert "".join(i.text for i in items if isinstance(i, TextDelta)) == "All done here."
    assert stream.result.path == ("front", "helper") and stream.result.output == "All done here."


async def test_an_async_stream_has_a_text_view() -> None:
    llm, _ = fake_llm("Hello from the agent.")
    stream = oq.Agent(llm).astream("hi")

    assert "".join([piece async for piece in stream.text()]) == "Hello from the agent."
    assert stream.result.text == "Hello from the agent."


def test_reading_the_result_before_the_stream_ends_is_an_error() -> None:
    stream = oq.Agent(fake_llm("hi")[0]).stream("hi")

    with pytest.raises(RuntimeError, match="not finished"):
        _ = stream.result

    stream.close()


def test_a_batch_keeps_the_input_order_and_returns_failures_in_place() -> None:
    guarded = oq.Agent(fake_llm()[0], input_guardrails=[NoRefundTalk()])

    results = guarded.batch(["hello", "refund please", "bye"], max_concurrency=2)

    assert isinstance(results[1], GuardrailViolationError)
    assert [r.text for r in results if isinstance(r, oq.AgentResult)] == ["ok", "ok"]

    with pytest.raises(GuardrailViolationError):
        guarded.batch(["refund please"], return_exceptions=False)


def test_a_run_timeout_stops_a_slow_run() -> None:
    @oq.tool
    async def slow() -> str:
        """Takes long."""
        await asyncio.sleep(5)
        return "late"

    llm, _ = fake_llm(Reply.tool("slow"), "never", clock=False)

    with pytest.raises(oq.errors.AgentTimeoutError):
        oq.Agent(llm, tools=[slow]).run("go", timeout=0.3)


def test_the_repr_is_one_line_per_step() -> None:
    llm, _ = fake_llm(Reply.tool("find_order", order_id="ORD-1"), "In transit.")
    text = repr(oq.Agent(llm, name="support", tools=[find_order]).run("where?"))

    assert text.startswith("AgentResult(final, support, 2 steps, 1 tool calls")
    assert "find_order" in text and "In transit." in text
    assert repr(oq.Agent(llm, name="support")).startswith("Agent('support'")


# ============================================================================
# TYPED DEPS
# ============================================================================


@dataclass
class Clinic:
    name: str
    open_days: list[str]


@oq.tool
def opening_days(ctx: oq.ToolContext[Clinic]) -> str:
    """When the clinic is open."""
    clinic: Clinic = ctx.deps  # typed: mypy checks this line
    return f"{clinic.name}: {', '.join(clinic.open_days)}"


def test_typed_deps_reach_tools_and_instructions() -> None:
    llm, fake = fake_llm(Reply.tool("opening_days"), "Monday and Friday.")
    agent: oq.Agent[str, Clinic] = oq.Agent(
        llm, deps_type=Clinic, tools=[opening_days], instructions=lambda ctx: f"You answer for {ctx.deps.name}."
    )

    result = agent.run("When are you open?", deps=Clinic("Yaba Clinic", ["Monday", "Friday"]))

    assert result.text == "Monday and Friday."
    assert fake.requests[0].messages[0].text == "You answer for Yaba Clinic."
    assert result.executions[0].result.content == "Yaba Clinic: Monday, Friday"
    assert "open_days" not in json.dumps([m.model_dump(mode="json") for m in fake.requests[1].messages])  # never sent


@pytest.mark.parametrize("deps", [None, {"name": "Yaba Clinic"}])
def test_a_run_without_the_right_deps_is_refused_before_any_model_call(deps: Any) -> None:
    llm, fake = fake_llm("never")
    agent = oq.Agent(llm, name="desk", deps_type=Clinic)

    with pytest.raises(oq.errors.ConfigurationError, match=r"desk.*deps=Clinic"):
        agent.run("hi", deps=deps)

    assert fake.requests == []


def test_a_handoff_target_with_a_deps_type_checks_the_shared_deps() -> None:
    llm, _ = fake_llm(Reply.tool("transfer_to_nurse"), "never")
    nurse = oq.Agent(name="nurse", description="Medical questions.", deps_type=Clinic)
    desk = oq.Agent(llm, name="desk", handoffs=[nurse])

    with pytest.raises(oq.errors.ConfigurationError, match="nurse"):
        desk.run("I feel sick", deps="not a clinic")
