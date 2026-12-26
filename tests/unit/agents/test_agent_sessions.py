"""Sessions and history: conversations that continue across runs, restarts and processes, without corruption."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

import orqestra as oq
from orqestra.messages import validate_conversation
from orqestra.stores import InMemorySessionStore, SQLiteSessionStore
from orqestra.testing import FakeClock, FakeProvider, Reply


def fake_llm(*replies: Any) -> tuple[oq.LLM, FakeProvider]:
    fake = FakeProvider(replies)

    return oq.LLM("fake:m", settings=oq.Settings(), providers={"fake": fake}, clock=FakeClock()), fake


def texts(messages: list[Any]) -> list[str]:
    return [m.text for m in messages if m.role in ("user", "assistant") and m.text]


@oq.tool
def lookup(item: str) -> str:
    """Look something up."""
    return f"{item}: found"


# ============================================================================
# CONTINUING A CONVERSATION
# ============================================================================


def test_a_session_remembers_earlier_turns() -> None:
    llm, fake = fake_llm("Hi Amaka!", "Your name is Amaka.")
    agent = oq.Agent(llm, instructions="Be kind.")

    first = agent.run("My name is Amaka", session="customer-42")
    second = agent.run("What is my name?", session="customer-42")

    assert fake.requests[1].messages[0].text == "Be kind."  # the instructions are sent, never stored
    assert texts(fake.requests[1].messages) == ["My name is Amaka", "Hi Amaka!", "What is my name?"]
    assert second.session_id == "customer-42" and len(first.new_messages) == 2 and len(second.new_messages) == 2
    assert texts(second.messages) == ["My name is Amaka", "Hi Amaka!", "What is my name?", "Your name is Amaka."]


def test_sessions_are_kept_apart() -> None:
    llm, fake = fake_llm("a", "b")
    agent = oq.Agent(llm)

    agent.run("I am in Lagos", session="one")
    agent.run("Where am I?", session="two")

    assert texts(fake.requests[1].messages) == ["Where am I?"]


def test_a_session_keeps_tool_calls_with_their_results() -> None:
    llm, fake = fake_llm(Reply.tool("lookup", item="rice"), "Rice is found.", "Still found.")
    agent = oq.Agent(llm, tools=[lookup])

    agent.run("Do you have rice?", session="s")
    agent.run("And now?", session="s")

    roles = [m.role for m in fake.requests[2].messages]  # the second run's first call
    assert roles == ["user", "assistant", "tool", "assistant", "user"]
    validate_conversation(fake.requests[2].messages)


def test_a_failed_run_stores_nothing() -> None:
    store = InMemorySessionStore()

    class Block:
        name = "block"

        async def check(self, content: str, *, stage: str) -> oq.GuardrailResult:
            return oq.GuardrailResult.block("no")

    with pytest.raises(oq.errors.GuardrailViolationError):
        oq.Agent(fake_llm("x")[0], session_store=store, output_guardrails=[Block()]).run("hi", session="s")

    assert asyncio.run(store.load("s")).messages == []


async def test_runs_on_one_session_take_turns_in_one_process() -> None:
    llm, fake = fake_llm("first answer", "second answer")
    agent = oq.Agent(llm)

    await asyncio.gather(agent.arun("first", session="s"), agent.arun("second", session="s"))

    record = await agent.session_store.load("s")
    assert texts(record.messages) == ["first", "first answer", "second", "second answer"]
    assert texts(fake.requests[1].messages) == ["first", "first answer", "second"]  # the second run saw the first
    validate_conversation(record.messages)


# ============================================================================
# HISTORY POLICY
# ============================================================================


def _conversation() -> list[Any]:
    call = oq.ToolCall(name="lookup", arguments={"item": "rice"})

    return [
        oq.user("turn 1"),
        oq.assistant("answer 1"),
        oq.user("turn 2"),
        oq.assistant(tool_calls=[call]),
        call.respond("a very long lookup result " * 50),
        oq.assistant("answer 2"),
        oq.user("turn 3"),
        oq.assistant("answer 3"),
    ]


def test_history_keeps_whole_turns_so_tool_calls_keep_their_results() -> None:
    kept = oq.History(max_turns=2).apply(_conversation())

    assert kept[0].text == "turn 2" and len(kept) == 6
    validate_conversation(kept)


def test_history_by_tokens_keeps_the_newest_turns_that_fit() -> None:
    kept = oq.History(max_tokens=40).apply(_conversation())

    assert texts(kept) == ["turn 3", "answer 3"]
    assert texts(oq.History(max_tokens=1).apply(_conversation())) == ["turn 3", "answer 3"]  # the newest turn always stays


def test_history_can_clear_old_tool_results_and_keep_them_paired() -> None:
    kept = oq.History(clear_tool_results_after=1).apply(_conversation())

    tool = next(m for m in kept if m.role == "tool")
    assert "removed from the history" in tool.text and len(kept) == 8
    validate_conversation(kept)


@pytest.mark.parametrize(
    "bad",
    [
        {"max_turns": 0},
        {"max_tokens": 0},
        {"clear_tool_results_after": -1},
        {"summarize": True},  # nothing would ever be summarised
        {"max_turns": 2, "summary_model": "openai:gpt-4o-mini"},  # summary_model without summarize
        {"max_turns": 2, "summarize": True, "summary_words": 5},
    ],
)
def test_bad_history_settings_are_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        oq.History(**bad)


def test_the_history_policy_shapes_what_the_model_sees_but_the_store_keeps_everything() -> None:
    llm, fake = fake_llm("a1", "a2", "a3")
    agent = oq.Agent(llm, history=oq.History(max_turns=1))

    for text in ("one", "two", "three"):
        agent.run(text, session="s")

    assert texts(fake.requests[2].messages) == ["two", "a2", "three"]
    assert len(asyncio.run(agent.session_store.load("s")).messages) == 6


# ============================================================================
# SUMMARIES OF OLDER TURNS
# ============================================================================


def stored(agent: oq.Agent[Any], session: str) -> list[Any]:
    return asyncio.run(agent.session_store.load(session)).messages


def test_turns_that_no_longer_fit_are_summarised_and_the_summary_is_stored() -> None:
    summary = Reply("Amaka lives in Lagos and asked about trains.", usage=oq.Usage(output_tokens=7))
    llm, fake = fake_llm("a1", "a2", summary, Reply("a3", usage=oq.Usage(output_tokens=3)))
    agent = oq.Agent(llm, history=oq.History(max_turns=1, summarize=True))

    for text in ("I am Amaka from Lagos", "Any trains to Ibadan?"):
        agent.run(text, session="s")

    third = agent.run("Where do I live?", session="s")

    summary_request, run_request = fake.requests[2], fake.requests[3]
    assert "Amaka from Lagos" in summary_request.messages[-1].text and "Any trains" not in summary_request.messages[-1].text
    assert run_request.messages[0].role == "system" and "Amaka lives in Lagos" in run_request.messages[0].text
    assert texts(run_request.messages) == ["Any trains to Ibadan?", "a2", "Where do I live?"]

    records = stored(agent, "s")
    summaries = [m for m in records if m.metadata.get("orqestra") == "summary"]
    assert len(summaries) == 1 and summaries[0].metadata["covers"] == 2
    assert len(records) == 7  # all six conversation messages are kept, plus the summary record
    assert third.usage.output_tokens == 10  # the summary call counts in the run
    validate_conversation(run_request.messages)


def test_a_stored_summary_is_reused_while_it_covers_enough_and_extended_when_not() -> None:
    llm, fake = fake_llm("a1", "a2", "S1: Amaka, Lagos.", "a3", "b1", "S2: Amaka, Lagos, trains.", "a5")
    short = oq.Agent(llm, history=oq.History(max_turns=1, summarize=True))
    longer = oq.Agent(llm, history=oq.History(max_turns=3, summarize=True), session_store=short.session_store)

    for text in ("one", "two", "three"):
        short.run(text, session="s")

    longer.run("b-question", session="s")  # its limit drops nothing the stored summary does not cover: no new call

    assert len(fake.requests) == 5
    assert "S1" in fake.requests[4].messages[0].text
    assert texts(fake.requests[4].messages) == ["two", "a2", "three", "a3", "b-question"]

    short.run("five", session="s")  # more turns drop out: the summary is extended, not rewritten from the start

    extend = fake.requests[5].messages[-1].text
    assert "Previous summary:\nS1: Amaka, Lagos." in extend and "User: two" in extend and "User: one" not in extend
    assert "S2" in fake.requests[6].messages[0].text
    assert [m.metadata["covers"] for m in stored(short, "s") if m.metadata.get("orqestra") == "summary"] == [2, 6]


def test_a_failed_summary_leaves_the_old_turns_out_and_the_run_goes_on() -> None:
    from orqestra.errors import InvalidRequestError

    llm, fake = fake_llm("a1", "a2", InvalidRequestError("no", provider="fake"), "a3")
    agent = oq.Agent(llm, history=oq.History(max_turns=1, summarize=True))

    for text in ("one", "two"):
        agent.run(text, session="s")

    result = agent.run("three", session="s")

    assert result.text == "a3"
    assert texts(fake.requests[-1].messages) == ["two", "a2", "three"]
    assert not any(m.metadata.get("orqestra") == "summary" for m in stored(agent, "s"))


def test_summary_records_are_never_shown_as_conversation_without_summarize() -> None:
    llm, fake = fake_llm("a1", "a2", "S", "a3", "a4")
    summarising = oq.Agent(llm, history=oq.History(max_turns=1, summarize=True))
    plain = oq.Agent(llm, session_store=summarising.session_store)

    for text in ("one", "two", "three"):
        summarising.run(text, session="s")

    plain.run("four", session="s")

    assert [m.role for m in fake.requests[-1].messages].count("system") == 0
    assert texts(fake.requests[-1].messages) == ["one", "a1", "two", "a2", "three", "a3", "four"]


def test_a_separate_model_can_write_the_summaries() -> None:
    fake = FakeProvider(["a1", "a2", "a3"])
    cheap = FakeProvider(["Short summary."])
    llm = oq.LLM("fake:m", settings=oq.Settings(), providers={"fake": fake, "cheap": cheap}, clock=FakeClock())
    agent = oq.Agent(llm, history=oq.History(max_turns=1, summarize=True, summary_model="cheap:small"))

    for text in ("one", "two", "three"):
        agent.run(text, session="s")

    assert len(cheap.requests) == 1 and "Short summary." in fake.requests[-1].messages[0].text


# ============================================================================
# SQLITE: RESTARTS AND SEVERAL PROCESSES
# ============================================================================


def test_a_conversation_continues_after_a_restart(tmp_path: Path) -> None:
    db = tmp_path / "chats.db"
    oq.Agent(fake_llm("Hello Amaka")[0], session_store=SQLiteSessionStore(db)).run("I am Amaka", session="c1")

    llm, fake = fake_llm("You are Amaka.")  # a new process: a new agent, a new store object on the same file
    result = oq.Agent(llm, session_store=SQLiteSessionStore(db)).run("Who am I?", session="c1")

    assert texts(fake.requests[0].messages) == ["I am Amaka", "Hello Amaka", "Who am I?"]
    assert SQLiteSessionStore(db).session_ids() == ["c1"] and len(result.messages) == 4


async def test_two_processes_writing_one_session_never_lose_or_interleave_a_turn(tmp_path: Path) -> None:
    db = tmp_path / "chats.db"
    gate = asyncio.Event()

    @oq.tool
    async def wait_for_bank() -> str:
        """Wait for the bank."""
        await gate.wait()
        return "the bank answered"

    slow = oq.Agent(fake_llm(Reply.tool("wait_for_bank"), "slow answer")[0], tools=[wait_for_bank], session_store=SQLiteSessionStore(db))
    fast = oq.Agent(fake_llm("fast answer")[0], session_store=SQLiteSessionStore(db))

    task = asyncio.create_task(slow.arun("first", session="s"))
    await asyncio.sleep(0.2)  # the slow run has read the session and is waiting in its tool
    await fast.arun("second", session="s")
    gate.set()
    await task

    record = await SQLiteSessionStore(db).load("s")
    assert texts(record.messages) == ["second", "fast answer", "first", "slow answer"]
    assert record.version == 2
    validate_conversation(record.messages)


async def test_clearing_a_session_forgets_it(tmp_path: Path) -> None:
    store = SQLiteSessionStore(tmp_path / "chats.db")
    agent = oq.Agent(fake_llm("hi")[0], session_store=store)

    await agent.arun("hello", session="s")
    await store.clear("s")

    assert (await store.load("s")).messages == [] and store.session_ids() == []
