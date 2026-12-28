"""Conversations that continue across runs: ``History`` decides what the model sees, a ``SessionStore`` keeps it all.

    agent = oq.Agent("openai:gpt-4o-mini", session_store=oq.stores.SQLiteSessionStore("chats.db"),
                     history=oq.History(max_turns=20))
    agent.run("My name is Amaka.", session="customer-42")
    agent.run("What is my name?", session="customer-42")      # remembers, even after a restart

The store keeps every message; nothing is trimmed in storage. ``History`` only shapes what is sent to the model, and
it cuts at whole turns (a user message and everything after it), so a tool call is never separated from its result.

With ``summarize=True`` the turns that no longer fit are not just dropped: a model writes a short summary of them, the
summary is stored in the session as its own record (the original messages stay), and the model sees the summary
followed by the recent turns. Each later summary builds on the previous one, so a long conversation costs one small
call now and then, never a re-read of everything.

Two runs on the same session in one process take turns. Across processes, the store's version check catches a
conflicting write; the run's messages are then added after the other run's, so nothing is lost or interleaved.
"""

from __future__ import annotations

import asyncio
import logging
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from orqestra.core.errors import OperationCancelledError, SessionConflictError
from orqestra.core.messages import AIMessage, HumanMessage, Message, SystemMessage, ToolMessage
from orqestra.core.protocols import SessionRecord, SessionStore
from orqestra.core.usage import Usage
from orqestra.llm.routing.estimate import _message_tokens

if TYPE_CHECKING:
    from orqestra.core.context import RunContext
    from orqestra.llm.client import LLM

__all__ = ["History", "Prepared", "is_summary", "load_session", "prepare_history", "save_session", "session_lock"]

logger = logging.getLogger("orqestra.agents")

SUMMARY_MARK = "summary"
"""``message.metadata["orqestra"]`` of a stored summary record."""

SUMMARY_PROMPT = (
    "Summarise the conversation below for the assistant who will continue it. Keep what matters later: who the user "
    "is, names, numbers, dates, decisions, promises, open questions and what each tool found. Leave out greetings and "
    "small talk. Write plain sentences, at most {words} words. If a previous summary is given, merge it in."
)


@dataclass(frozen=True, slots=True)
class History:
    """How much of a stored conversation the model sees on the next run.

    A session keeps the whole conversation; ``History`` only decides what is sent to the model. Long chats then
    stay affordable and inside the model's context window, and nothing is lost from the store. Give it to an
    agent with ``history=``.

    Args:
        max_turns: Keep the last this many turns (a turn starts at a user message). ``None``: no limit.
        max_tokens: Keep the newest turns that fit in about this many tokens (estimated). ``None``: no limit.
            The newest turn is always kept, even when it alone is larger.
        clear_tool_results_after: Replace the content of tool results older than this many turns with a short note,
            keeping the call and its result paired. Large lookups from long ago then cost almost nothing.
        summarize: Summarise the turns that ``max_turns`` / ``max_tokens`` leave out instead of dropping them. Needs a
            limit. The summary is stored in the session, so it is written once and extended later.
        summary_model: The model that writes summaries, e.g. ``"openai:gpt-4o-mini"``. ``None``: the agent's model.
            Its cost counts in the run.
        summary_words: About how long a summary may be.

    Example:
        ```python
        import orqestra as oq

        oq.History(max_turns=10)                                    # the last ten exchanges
        oq.History(max_tokens=8_000, clear_tool_results_after=3)    # a token budget; old lookups shortened
        recent = oq.History(max_turns=6, summarize=True)            # older turns become a running summary

        agent = oq.Agent("openai:gpt-4o-mini", history=recent)
        ```
    """

    max_turns: int | None = None
    max_tokens: int | None = None
    clear_tool_results_after: int | None = None
    summarize: bool = False
    summary_model: str | None = None
    summary_words: int = 200

    def __post_init__(self) -> None:
        for name in ("max_turns", "max_tokens"):
            value = getattr(self, name)

            if value is not None and value < 1:
                raise ValueError(f"History {name} must be at least 1 (or None for no limit).")

        if self.clear_tool_results_after is not None and self.clear_tool_results_after < 0:
            raise ValueError("History clear_tool_results_after cannot be negative.")

        if self.summarize and self.max_turns is None and self.max_tokens is None:
            raise ValueError("History(summarize=True) needs max_turns or max_tokens: they decide which turns are summarised.")

        if self.summary_words < 20:
            raise ValueError("History summary_words must be at least 20.")

        if self.summary_model is not None and not self.summarize:
            raise ValueError("History summary_model is only used with summarize=True.")

    def apply(self, messages: Sequence[Message]) -> list[Message]:
        """The part of ``messages`` the model should see. Never splits a tool call from its result.

        Stored summary records are left out here; ``prepare_history`` shows them.
        """
        conversation = [message for message in messages if not is_summary(message)]

        return self._shape(conversation[self.keep_from(conversation) :])

    def keep_from(self, messages: Sequence[Message]) -> int:
        """The index of the first message the limits keep (always at the start of a turn)."""
        turns = _turns(messages)
        total = len(turns)

        if self.max_turns is not None:
            turns = turns[-self.max_turns :]

        if self.max_tokens is not None and turns:
            kept: list[list[Message]] = []
            used = 0

            for turn in reversed(turns):
                size = sum(_message_tokens(message) for message in turn)

                if kept and used + size > self.max_tokens:
                    break

                kept.append(turn)
                used += size

            turns = list(reversed(kept))

        dropped = total - len(turns)

        return sum(len(turn) for turn in _turns(messages)[:dropped])

    def _shape(self, messages: Sequence[Message]) -> list[Message]:
        turns = _turns(messages)

        if self.clear_tool_results_after is not None:
            cutoff = len(turns) - self.clear_tool_results_after
            turns = [_cleared(turn) if index < cutoff else turn for index, turn in enumerate(turns)]

        return [message for turn in turns for message in turn]


def is_summary(message: Message) -> bool:
    """Whether ``message`` is a stored summary record (not part of the conversation itself)."""
    return isinstance(message, SystemMessage) and message.metadata.get("orqestra") == SUMMARY_MARK


@dataclass(frozen=True, slots=True)
class Prepared:
    """What the model sees from a stored session, and a new summary record to store (if one was written)."""

    shown: list[Message]
    summary: SystemMessage | None = None
    usage: Usage | None = None


async def prepare_history(history: History | None, stored: Sequence[Message], *, llm: LLM, ctx: RunContext) -> Prepared:
    """Shape a stored conversation for the model, writing or extending the summary when ``history.summarize`` is on.

    A summary that cannot be written (the model fails) is logged and the turns are simply left out, so the run goes on.
    """
    conversation = [message for message in stored if not is_summary(message)]

    if history is None:
        return Prepared(conversation)

    start = history.keep_from(conversation)

    if not history.summarize:
        return Prepared(history._shape(conversation[start:]))

    previous = next((message for message in reversed(stored) if is_summary(message)), None)
    covered = int(previous.metadata.get("covers", 0)) if previous is not None else 0
    covered = min(covered, len(conversation))

    if start <= covered:  # the stored summary already covers everything left out
        shown = history._shape(conversation[covered:])

        return Prepared([_summary_note(previous.text), *shown] if previous is not None else shown)

    try:
        text, usage = await _summarise(history, previous.text if previous is not None else None, conversation[covered:start], llm=llm, ctx=ctx)
    except OperationCancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - a missing summary must not lose the user's turn
        logger.warning("History summary failed (%s); older turns are left out instead.", type(exc).__name__)
        shown = history._shape(conversation[start:])

        return Prepared([_summary_note(previous.text), *shown] if previous is not None else shown)

    record = SystemMessage(text, metadata={"orqestra": SUMMARY_MARK, "covers": start})

    return Prepared([_summary_note(text), *history._shape(conversation[start:])], record, usage)


def _summary_note(text: str) -> SystemMessage:
    return SystemMessage(f"Summary of the earlier conversation (older messages are not shown):\n{text}")


async def _summarise(history: History, previous: str | None, messages: Sequence[Message], *, llm: LLM, ctx: RunContext) -> tuple[str, Usage]:
    lines = [f"Previous summary:\n{previous}\n"] if previous else []
    lines.append("Conversation:")
    lines.extend(_line(message) for message in messages)
    prompt = [SystemMessage(SUMMARY_PROMPT.format(words=history.summary_words)), HumanMessage("\n".join(lines))]
    reply = await llm.achat(prompt, model=history.summary_model, context=ctx.child())
    text = reply.text.strip()

    if not text:
        raise ValueError("the summary came back empty")

    return text, reply.usage


def _line(message: Message) -> str:
    if isinstance(message, HumanMessage):
        return f"User: {message.text}"

    if isinstance(message, ToolMessage):
        result = message.text if len(message.text) <= 2_000 else message.text[:2_000] + " [...]"
        return f"Tool result{' (error)' if message.is_error else ''}: {result}"

    if isinstance(message, AIMessage):
        calls = "; ".join(f"called {call.name}({_short(call.arguments)})" for call in message.tool_calls)
        return f"Assistant: {message.text}" + (f" [{calls}]" if calls else "")

    return f"{type(message).__name__.removesuffix('Message')}: {message.text}"


def _short(arguments: Any) -> str:
    text = str(arguments)
    return text if len(text) <= 300 else text[:300] + "..."


def _turns(messages: Sequence[Message]) -> list[list[Message]]:
    """Split at user messages. Anything before the first user message belongs to the first turn."""
    turns: list[list[Message]] = []

    for message in messages:
        if isinstance(message, HumanMessage) or not turns:
            turns.append([message])
        else:
            turns[-1].append(message)

    return turns


def _cleared(turn: list[Message]) -> list[Message]:
    out: list[Message] = []

    for message in turn:
        if isinstance(message, ToolMessage) and not message.is_error:
            message = message.model_copy(update={"content": "[result removed from the history to save space]"})

        out.append(message)

    return out


# ============================================================================
# LOADING AND SAVING
# ============================================================================

_LOCKS: weakref.WeakValueDictionary[tuple[int, str, int], asyncio.Lock] = weakref.WeakValueDictionary()


def session_lock(store: SessionStore, session_id: str) -> asyncio.Lock:
    """The lock that makes runs on one session in this process take turns (one per store, session and event loop)."""
    key = (id(store), session_id, id(asyncio.get_running_loop()))
    lock = _LOCKS.get(key)

    if lock is None:
        lock = asyncio.Lock()
        _LOCKS[key] = lock

    return lock


async def load_session(store: SessionStore, session_id: str) -> SessionRecord:
    return await store.load(session_id)


async def save_session(
    store: SessionStore, session_id: str, messages: Sequence[Message], *, expected_version: int, attempts: int = 5
) -> SessionRecord:
    """Append a run's messages. If another process wrote first, they go after its messages (whole turns, in order).

    Raises:
        SessionConflictError: Still conflicting after ``attempts`` tries (a very busy session).
        StorageError: The store failed.
    """
    version = expected_version

    for attempt in range(1, attempts + 1):
        try:
            return await store.append(session_id, messages, expected_version=version)
        except SessionConflictError as conflict:
            if attempt == attempts:
                raise

            version = conflict.actual if isinstance(conflict.actual, int) else (await store.load(session_id)).version

    raise AssertionError("unreachable")  # pragma: no cover
