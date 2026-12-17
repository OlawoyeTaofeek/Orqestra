"""Tests for orqestra.core.events."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from orqestra.core.errors import (
    InvalidResponseError,
    RateLimitError,
    SchemaVersionError,
    SerializationError,
)
from orqestra.core.events import (
    EVENT_TYPES,
    STREAM_EVENT_TYPES,
    Citation,
    CitationDelta,
    CustomEvent,
    ErrorInfo,
    Event,
    EventBus,
    EventLog,
    LLMRequestCompleted,
    LLMRequestStarted,
    ReasoningDelta,
    RefusalDelta,
    RunCompleted,
    RunFailed,
    RunStarted,
    StreamAccumulator,
    StreamEnd,
    StreamErrorEvent,
    StreamStart,
    TextDelta,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
    ToolFailed,
    UnknownEvent,
    UsageEvent,
    collect_stream,
    event_from_dict,
    event_from_json,
    event_to_dict,
    parse_stream_event,
    preview,
)
from orqestra.core.types import ChatResponse


# --------------------------------------------------------------------- helpers
def _explode(event: object) -> None:
    raise ZeroDivisionError


class TestPreview:
    def test_none_and_short(self) -> None:
        assert preview(None) is None
        assert preview("hi") == "hi"

    def test_json_and_clip(self) -> None:
        assert preview({"a": 1}) == '{"a": 1}'
        out = preview("x" * 600, 100)
        assert out is not None and out.endswith("[+500 chars]")

    def test_unserialisable(self) -> None:
        assert preview({1, 2}) is not None


class TestErrorInfo:
    def test_from_orqestra_error(self) -> None:
        info = ErrorInfo.from_exception(RateLimitError("slow", provider="openai", model="gpt-5", status_code=429))
        assert info.type == "RateLimitError"
        assert info.retryable and info.status_code == 429
        assert info.provider == "openai" and info.model == "gpt-5"

    def test_from_plain_exception(self) -> None:
        info = ErrorInfo.from_exception(ValueError("boom"))
        assert info.code == "unexpected_error" and info.message == "boom"
        assert not info.retryable

    def test_long_message_clipped(self) -> None:
        assert "[+" in ErrorInfo.from_exception(ValueError("x" * 3000)).message


# ------------------------------------------------------------ stream events
def _stream() -> list[Any]:
    return [
        StreamStart(id="resp_1", model="gpt-5", provider="openai"),
        ReasoningDelta(text="think", signature="sig"),
        TextDelta(text="Hel"),
        TextDelta(text="lo"),
        ToolCallStart(index=0, id="call_a", name="search"),
        ToolCallDelta(index=0, arguments='{"q":'),
        ToolCallDelta(index=0, arguments='"x"}'),
        ToolCallEnd(index=0),
        UsageEvent(usage={"prompt_tokens": 10}),
        UsageEvent(usage={"prompt_tokens": 10, "completion_tokens": 5}),
        StreamEnd(finish_reason="stop"),
    ]


class TestStreamEvents:
    def test_registry_matches_union(self) -> None:
        assert "text.delta" in STREAM_EVENT_TYPES
        assert all(cls.model_fields["type"].default == name for name, cls in STREAM_EVENT_TYPES.items())

    def test_parse_roundtrip(self) -> None:
        event = TextDelta(text="hi")
        assert parse_stream_event(event.to_dict()) == event

    def test_parse_invalid(self) -> None:
        with pytest.raises(SerializationError):
            parse_stream_event({"type": "nope"})


class TestAccumulator:
    def test_builds_response(self) -> None:
        acc = StreamAccumulator().feed(_stream())
        res = acc.to_response()
        assert res.text == "Hello"
        assert res.reasoning == "think"
        assert res.message.parts[0].type == "reasoning"  # reasoning ahead of text
        assert res.tool_calls[0].name == "search" and res.tool_calls[0].arguments == {"q": "x"}
        assert res.tool_calls[0].id == "call_a"
        assert res.finish_reason == "tool_calls"  # "stop" + tool calls is normalised
        assert res.usage.input_tokens == 10 and res.usage.output_tokens == 5
        assert (res.model, res.provider, res.id) == ("gpt-5", "openai", "resp_1")
        assert acc.done and not acc.is_partial

    def test_signature_kept(self) -> None:
        part = StreamAccumulator().feed(_stream()).to_message().parts[0]
        assert part.type == "reasoning" and part.signature == "sig"  # type: ignore[union-attr]

    def test_cumulative_usage_not_double_counted(self) -> None:
        acc = StreamAccumulator()
        acc.add(UsageEvent(usage={"input_tokens": 7, "output_tokens": 1}, cumulative=True))
        acc.add(UsageEvent(usage={"input_tokens": 7, "output_tokens": 9}, cumulative=True))
        assert acc.usage.input_tokens == 7 and acc.usage.output_tokens == 9

    def test_incremental_usage_added(self) -> None:
        acc = StreamAccumulator()
        acc.add(UsageEvent(usage={"input_tokens": 3}, cumulative=False))
        acc.add(UsageEvent(usage={"input_tokens": 4}, cumulative=False))
        assert acc.usage.input_tokens == 7

    def test_invalid_tool_json_is_recorded_not_raised(self) -> None:
        acc = StreamAccumulator().feed(
            [ToolCallStart(index=0, name="f"), ToolCallDelta(index=0, arguments='{"a":'), StreamEnd()]
        )
        call = acc.tool_calls[0]
        assert not call.arguments_valid and call.raw_arguments == '{"a":'

    def test_tool_call_without_arguments(self) -> None:
        call = StreamAccumulator().feed([ToolCallStart(index=0, name="ping")]).tool_calls[0]
        assert call.arguments == {} and call.arguments_valid

    def test_name_and_id_may_arrive_on_delta(self) -> None:
        call = StreamAccumulator().feed([ToolCallDelta(index=1, id="c9", name="f", arguments="{}")]).tool_calls[0]
        assert (call.id, call.name) == ("c9", "f")

    def test_parallel_calls_ordered_by_index(self) -> None:
        acc = StreamAccumulator().feed(
            [
                ToolCallStart(index=1, id="b", name="second"),
                ToolCallStart(index=0, id="a", name="first"),
            ]
        )
        assert [c.name for c in acc.tool_calls] == ["first", "second"]

    def test_nameless_call_raises(self) -> None:
        with pytest.raises(InvalidResponseError):
            StreamAccumulator().feed([ToolCallDelta(index=0, arguments="{}")]).tool_calls  # noqa: B018

    def test_refusal_and_citation(self) -> None:
        acc = StreamAccumulator().feed(
            [TextDelta(text="see"), CitationDelta(citation=Citation(title="T")), RefusalDelta(text="no"), StreamEnd(finish_reason="refusal")]
        )
        msg = acc.to_message()
        assert msg.refusal is not None and msg.refusal.reason == "no"
        assert msg.parts[0].citations[0].title == "T"  # type: ignore[union-attr]
        assert acc.finish_reason == "refusal"

    def test_error_marks_partial(self) -> None:
        acc = StreamAccumulator().feed(
            [TextDelta(text="part"), StreamErrorEvent(error=ErrorInfo(type="StreamError", code="stream_error"))]
        )
        assert acc.is_partial and acc.error is not None
        assert acc.finish_reason == "error" and acc.text == "part"

    def test_missing_model_raises(self) -> None:
        with pytest.raises(InvalidResponseError):
            StreamAccumulator().feed([TextDelta(text="x")]).to_response()
        res = StreamAccumulator().feed([TextDelta(text="x")]).to_response(model="m", provider="p")
        assert isinstance(res, ChatResponse) and res.text == "x"

    def test_empty_stream_message(self) -> None:
        assert StreamAccumulator().to_message().is_empty

    def test_collect_stream(self) -> None:
        async def gen() -> AsyncIterator[Any]:
            for event in _stream():
                yield event

        res = asyncio.run(collect_stream(gen()))
        assert res.text == "Hello"


# ---------------------------------------------------------- lifecycle events
class TestEvents:
    def test_registry(self) -> None:
        assert "run.started" in EVENT_TYPES and "custom" in EVENT_TYPES
        assert all(cls.model_fields["type"].default == name for name, cls in EVENT_TYPES.items())

    def test_defaults(self) -> None:
        event = RunStarted(name="agent")
        assert event.event_id.startswith("evt_") and event.type == "run.started"
        assert event.timestamp.tzinfo is not None

    def test_summary_and_matches(self) -> None:
        event = LLMRequestStarted(request_id="req_1", provider="openai", model="gpt-5", run_id="run_1")
        assert event.summary() == "llm.request.started run=run_1 provider=openai model=gpt-5"
        assert event.matches("llm.*") and event.matches(LLMRequestStarted) and not event.matches("tool.*")

    def test_usage_coerced(self) -> None:
        done = RunCompleted(usage={"prompt_tokens": 4, "completion_tokens": 2})
        assert done.usage.total_tokens == 6

    def test_from_response(self) -> None:
        res = ChatResponse(model="m", provider="p", message="hi", usage={"input_tokens": 2, "output_tokens": 3})
        event = LLMRequestCompleted.from_response(res, run_id="run_1")
        assert event.run_id == "run_1" and event.usage.total_tokens == 5 and event.response_preview == "hi"

    def test_roundtrip_all_via_json(self) -> None:
        error = ErrorInfo.from_exception(ValueError("x"))
        events: list[Event] = [
            RunStarted(name="a"),
            RunFailed(error=error),
            ToolFailed(call_id="c", tool_name="t", error=error),
            CustomEvent(name="n", data={"k": [1, 2]}),
        ]
        for event in events:
            assert event_from_json(json.dumps(event_to_dict(event))) == event

    def test_unknown_type_is_forward_compatible(self) -> None:
        event = event_from_dict({"type": "future.thing", "run_id": "run_1", "shiny": True})
        assert isinstance(event, UnknownEvent)
        assert event.original_type == "future.thing" and event.payload == {"shiny": True}

    def test_newer_schema_rejected(self) -> None:
        with pytest.raises(SchemaVersionError):
            event_from_dict({"type": "run.started", "schema_version": 99})

    def test_invalid_records(self) -> None:
        with pytest.raises(SerializationError):
            event_from_dict({"type": "run.failed"})  # missing error
        with pytest.raises(SerializationError):
            event_from_dict({"no": "type"})
        with pytest.raises(SerializationError):
            event_from_json("{not json")
        with pytest.raises(SerializationError):
            event_from_dict([1])  # type: ignore[arg-type]


# ------------------------------------------------------------------ the bus
class TestBus:
    def test_subscribe_filter_and_unsubscribe(self) -> None:
        bus = EventBus()
        seen: list[str] = []
        sub = bus.subscribe(lambda e: seen.append(e.type), "run.*")
        bus.emit(RunStarted())
        bus.emit(LLMRequestStarted(request_id="r"))
        assert seen == ["run.started"]
        sub.unsubscribe()
        bus.emit(RunStarted())
        assert seen == ["run.started"] and bus.subscriber_count == 0

    def test_class_pattern_and_predicate(self) -> None:
        bus = EventBus()
        seen: list[Event] = []
        bus.subscribe(seen.append, RunStarted, predicate=lambda e: e.run_id == "run_1")
        bus.emit(RunStarted(run_id="run_1"))
        bus.emit(RunStarted(run_id="run_2"))
        assert len(seen) == 1

    def test_decorator(self) -> None:
        bus = EventBus()
        seen: list[str] = []

        @bus.on("tool.failed")
        def handler(event: Event) -> None:
            seen.append(event.type)

        bus.emit(ToolFailed(call_id="c", tool_name="t", error=ErrorInfo(type="E")))
        assert seen == ["tool.failed"]

    def test_subscription_context_manager(self) -> None:
        bus = EventBus()
        with bus.subscribe(lambda e: None):
            assert bus.subscriber_count == 1
        assert bus.subscriber_count == 0

    def test_failing_handler_is_isolated(self) -> None:
        bus = EventBus(on_error=lambda *_: None)
        seen: list[str] = []

        def bad(event: Event) -> None:
            raise RuntimeError("sink down")

        bus.subscribe(bad)
        bus.subscribe(lambda e: seen.append(e.type))
        bus.emit(RunStarted())
        assert seen == ["run.started"] and bus.handler_errors == 1

    def test_default_error_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        bus = EventBus()
        bus.subscribe(_explode)
        with caplog.at_level("WARNING", logger="orqestra.events"):
            bus.emit(RunStarted())
        assert "failed on run.started" in caplog.text

    def test_raise_errors_for_tests(self) -> None:
        bus = EventBus(raise_errors=True)
        bus.subscribe(_explode)
        with pytest.raises(ZeroDivisionError):
            bus.emit(RunStarted())

    def test_bind_stamps_context_and_shares_subscribers(self) -> None:
        bus = EventBus()
        log = bus.record()
        child = bus.bind(run_id="run_1", trace_id="t" * 32, attributes={"tenant": "acme"})
        out = child.emit(RunStarted(attributes={"env": "dev"}))
        assert out.run_id == "run_1" and out.trace_id == "t" * 32
        assert out.attributes == {"tenant": "acme", "env": "dev"}
        assert log.last == out
        assert bus.context == {}

    def test_bound_value_does_not_override_event(self) -> None:
        child = EventBus().bind(run_id="run_1")
        assert child.emit(RunStarted(run_id="run_2")).run_id == "run_2"

    def test_bind_rejects_unknown_field(self) -> None:
        with pytest.raises(TypeError):
            EventBus().bind(tenant="x")

    def test_sequence_numbers_per_run(self) -> None:
        bus = EventBus()
        a, b = bus.bind(run_id="run_a"), bus.bind(run_id="run_b")
        seq = [a.emit(RunStarted()).sequence, b.emit(RunStarted()).sequence, a.emit(RunStarted()).sequence]
        assert seq == [0, 0, 1]
        assert bus.emit(RunStarted()).sequence is None  # no run id, no sequence

    def test_sequence_forgotten_after_terminal_event(self) -> None:
        bus = EventBus().bind(run_id="run_a")
        bus.emit(RunStarted())
        bus.emit(RunCompleted())
        assert bus.emit(RunStarted()).sequence == 0

    def test_async_handler_in_sync_context(self) -> None:
        bus = EventBus()
        seen: list[str] = []

        async def handler(event: Event) -> None:
            seen.append(event.type)

        bus.subscribe(handler)
        bus.emit(RunStarted())
        assert seen == ["run.started"]

    def test_async_handler_inside_running_loop(self) -> None:
        bus = EventBus()
        seen: list[str] = []

        async def handler(event: Event) -> None:
            await asyncio.sleep(0)
            seen.append(event.type)

        async def main() -> None:
            bus.subscribe(handler)
            bus.emit(RunStarted())
            assert seen == []
            await bus.flush()

        asyncio.run(main())
        assert seen == ["run.started"]

    def test_aemit_awaits_and_isolates(self) -> None:
        bus = EventBus(on_error=lambda *_: None)
        seen: list[str] = []

        async def good(event: Event) -> None:
            await asyncio.sleep(0)
            seen.append("good")

        async def bad(event: Event) -> None:
            raise RuntimeError("x")

        bus.subscribe(good)
        bus.subscribe(bad)
        asyncio.run(bus.aemit(RunStarted()))
        assert seen == ["good"] and bus.handler_errors == 1

    def test_clear(self) -> None:
        bus = EventBus()
        sub = bus.subscribe(lambda e: None)
        bus.clear()
        assert bus.subscriber_count == 0 and not sub.active


class TestEventLog:
    def test_record_and_query(self) -> None:
        bus = EventBus()
        with bus.record() as log:
            bus.emit(RunStarted())
            bus.emit(LLMRequestStarted(request_id="r"))
        bus.emit(RunStarted())  # after the block: not recorded
        assert log.types() == ["run.started", "llm.request.started"]
        assert len(log.of_type(RunStarted)) == 1
        assert [e.type for e in log.matching("llm.*")] == ["llm.request.started"]
        assert len(log) == 2 and log[0].type == "run.started" and log
        assert log.summaries()[0].startswith("run.started")
        log.clear()
        assert not log and log.last is None

    def test_record_with_filter(self) -> None:
        bus = EventBus()
        log = bus.record("run.*")
        bus.emit(LLMRequestStarted(request_id="r"))
        assert isinstance(log, EventLog) and len(log) == 0


def test_custom_event_roundtrip_keeps_type() -> None:
    event = CustomEvent(name="x")
    assert event_from_dict(event_to_dict(event)).type == "custom"


def test_error_info_in_event_json_is_plain() -> None:
    event = RunFailed(error=ErrorInfo.from_exception(RateLimitError("slow")))
    data = event_to_dict(event)
    assert data["error"]["retryable"] is True
    json.dumps(data)