"""Tests for orqestra.core.serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from orqestra.core.blocks import ToolCall
from orqestra.core.errors import (
    OrqestraError,
    RateLimitError,
    SchemaVersionError,
    SerializationError,
)
from orqestra.core.events import CustomEvent, ErrorInfo
from orqestra.core.messages import assistant, system, user
from orqestra.core.serialization import (
    RecordCodec,
    RunSnapshot,
    dump,
    dumps,
    error_from_info,
    load,
    load_as,
    loads,
    migrate,
    read_jsonl,
    record_versions,
    redact,
    register_record,
    to_jsonl,
    unregister_record,
    write_jsonl,
)
from orqestra.core.types import ChatRequest, ChatResponse
from orqestra.core.usage import Usage


def response() -> ChatResponse:
    message = assistant("Checking", tool_calls=[ToolCall(name="weather", arguments={"city": "Lagos"})])
    return ChatResponse(model="m", provider="p", message=message, usage={"input_tokens": 4, "output_tokens": 6})


class TestRoundTrips:
    def test_message(self) -> None:
        message = user("hello")
        assert load(dump(message)) == message

    def test_messages(self) -> None:
        conversation = [system("be brief"), user("hi"), assistant("hello")]
        envelope = dump(conversation)
        assert envelope["record"] == "messages" and envelope["schema_version"] == 1
        assert load(envelope) == conversation
        assert load(dump([])) == []

    def test_request_response_usage(self) -> None:
        req = ChatRequest(messages="hi", temperature=0)
        res = response()
        assert load(dump(req)) == req
        assert load(dump(res)) == res
        assert load(dump(res.usage)) == res.usage

    def test_event(self) -> None:
        event = CustomEvent(name="checkpoint", data={"n": 1})
        assert load(dump(event)) == event

    def test_error(self) -> None:
        info = load(dump(RateLimitError("slow", provider="openai", status_code=429)))
        assert isinstance(info, ErrorInfo) and info.code == "rate_limit_exceeded" and info.retryable
        assert load(dump(info)) == info
        assert load(dump(RuntimeError("boom"))).type == "RuntimeError"  # type: ignore[attr-defined]

    def test_json_text(self) -> None:
        res = response()
        text = dumps(res)
        assert " " not in text.split('"record"')[0] and loads(text) == res
        assert loads(text.encode()) == res
        assert json.loads(dumps(res, indent=2))["record"] == "chat_response"
        assert dumps(res, sort_keys=True) == dumps(res, sort_keys=True)

    def test_non_ascii_stays_readable(self) -> None:
        assert "Ọjọ́" in dumps(user("Ọjọ́ dáadáa"))

    def test_load_as(self) -> None:
        res = response()
        assert load_as(dump(res), ChatResponse) == res
        assert load_as(dump(res), (ChatResponse, ChatRequest)) == res
        with pytest.raises(SerializationError, match="Expected a ChatRequest"):
            load_as(dump(res), ChatRequest)


class TestEnvelopeValidation:
    @pytest.mark.parametrize(
        "bad",
        [
            "text",
            {},
            {"record": "usage"},
            {"record": "usage", "schema_version": "1", "data": {}},
            {"record": "usage", "schema_version": True, "data": {}},
            {"record": "usage", "schema_version": 1},
            {"record": "", "schema_version": 1, "data": {}},
        ],
    )
    def test_malformed(self, bad: Any) -> None:
        with pytest.raises(SerializationError):
            load(bad)

    def test_unknown_record(self) -> None:
        with pytest.raises(SerializationError, match="Unknown record kind"):
            load({"record": "mystery", "schema_version": 1, "data": {}})

    def test_bad_json(self) -> None:
        with pytest.raises(SerializationError):
            loads("{not json")

    def test_invalid_data(self) -> None:
        with pytest.raises(SerializationError, match="usage"):
            load({"record": "usage", "schema_version": 1, "data": {"input_tokens": "lots"}})
        with pytest.raises(SerializationError):
            load({"record": "messages", "schema_version": 1, "data": {"not": "a list"}})

    def test_unstorable_object(self) -> None:
        with pytest.raises(SerializationError, match="Cannot store"):
            dump(object())

    def test_newer_version_is_refused(self) -> None:
        envelope = dump(Usage())
        envelope["schema_version"] = 99
        with pytest.raises(SchemaVersionError) as info:
            load(envelope)
        assert info.value.found == 99 and info.value.supported == 1
        with pytest.raises(SchemaVersionError):
            migrate("usage", {}, 2)


class TestMigrations:
    def setup_method(self) -> None:
        unregister_record("note")

    def teardown_method(self) -> None:
        unregister_record("note")

    def codec(self, version: int = 3) -> RecordCodec:
        return RecordCodec(
            name="note",
            version=version,
            matches=lambda o: isinstance(o, dict) and "text" in o,
            encode=lambda o: o,
            decode=lambda d: d,
            migrations={
                1: lambda d: {"text": d["body"]},                 # v1 -> v2: renamed field
                2: lambda d: {**d, "tags": []},                   # v2 -> v3: new field
            },
        )

    def test_chain_applies_in_order(self) -> None:
        register_record(self.codec())
        assert load({"record": "note", "schema_version": 1, "data": {"body": "hi"}}) == {"text": "hi", "tags": []}
        assert load({"record": "note", "schema_version": 2, "data": {"text": "hi"}}) == {"text": "hi", "tags": []}
        assert load(dump({"text": "x", "tags": ["a"]})) == {"text": "x", "tags": ["a"]}
        assert record_versions()["note"] == 3

    def test_gap_in_migrations_rejected_at_registration(self) -> None:
        bad = RecordCodec("note", 3, lambda o: False, lambda o: o, lambda d: d, {1: lambda d: d})
        with pytest.raises(ValueError, match="no migration"):
            register_record(bad)

    def test_failing_migration_is_a_serialization_error(self) -> None:
        register_record(self.codec())
        with pytest.raises(SerializationError, match="Migrating 'note' from version 1 failed"):
            load({"record": "note", "schema_version": 1, "data": {}})

    def test_duplicate_and_bad_registration(self) -> None:
        register_record(self.codec())
        with pytest.raises(ValueError, match="already registered"):
            register_record(self.codec())
        register_record(self.codec(), replace=True)
        with pytest.raises(ValueError):
            register_record(RecordCodec("x", 0, lambda o: False, lambda o: o, lambda d: d))
        with pytest.raises(ValueError):
            register_record(RecordCodec(" ", 1, lambda o: False, lambda o: o, lambda d: d))

    def test_encode_failure_is_wrapped(self) -> None:
        def explode(_: Any) -> Any:
            raise RuntimeError("nope")

        register_record(RecordCodec("note", 1, lambda o: o == "boom", explode, lambda d: d))
        with pytest.raises(SerializationError, match="Could not encode"):
            dump("boom")


class TestRunSnapshot:
    def snapshot(self) -> RunSnapshot:
        return RunSnapshot(
            agent="support",
            status="awaiting_approval",
            step=2,
            messages=(user("refund me"), assistant("sure")),
            usage=Usage(input_tokens=10, output_tokens=5, cost_usd=0.002),
            pending_tool_calls=(ToolCall(name="refund", arguments={"amount": 5}),),
            state={"ticket": 42, "notes": ["a"]},
        )

    def test_round_trip(self) -> None:
        snap = self.snapshot()
        loaded = load(dump(snap))
        assert loaded == snap and isinstance(loaded, RunSnapshot)
        assert loaded.messages[0].text == "refund me"  # type: ignore[attr-defined]
        assert loaded.usage.cost_usd == 0.002

    def test_status_properties(self) -> None:
        snap = self.snapshot()
        assert snap.resumable and not snap.is_terminal
        done = snap.advance(status="completed")
        assert done.is_terminal and not done.resumable and done.updated_at >= snap.updated_at

    def test_state_must_be_json(self) -> None:
        with pytest.raises(Exception, match="JSON"):
            RunSnapshot(state={"x": object()})

    def test_failed_run_keeps_typed_error(self) -> None:
        snap = RunSnapshot(status="failed", error=ErrorInfo.from_exception(RateLimitError("slow")))
        loaded = load_as(dump(snap), RunSnapshot)
        assert loaded.error is not None
        error = error_from_info(loaded.error)
        assert isinstance(error, RateLimitError) and error.retryable

    def test_defaults(self) -> None:
        snap = RunSnapshot()
        assert snap.run_id.startswith("run_") and snap.status == "running" and snap.step == 0


class TestErrorFromInfo:
    def test_known_code(self) -> None:
        error = error_from_info(ErrorInfo.from_exception(RateLimitError("x", provider="openai", status_code=429)))
        assert isinstance(error, RateLimitError) and error.provider == "openai" and error.status_code == 429

    def test_unknown_or_foreign(self) -> None:
        error = error_from_info(ErrorInfo.from_exception(ValueError("odd")))
        assert type(error) is OrqestraError and "odd" in error.message


class TestRedact:
    def test_keys_and_truncation(self) -> None:
        data = {"Authorization": "Bearer abc", "nested": [{"api_key": "k", "text": "x" * 20}], "n": 1}
        out = redact(data, max_chars=5)
        assert out["Authorization"] == "[REDACTED]"
        assert out["nested"][0]["api_key"] == "[REDACTED]"
        assert out["nested"][0]["text"] == "xxxxx...[+15 chars]" and out["n"] == 1
        assert data["nested"][0]["api_key"] == "k"  # input untouched

    def test_custom_keys_and_mask(self) -> None:
        assert redact({"ssn": "1"}, keys=["SSN"], mask="***") == {"ssn": "***"}

    def test_no_truncation_by_default(self) -> None:
        assert redact({"t": "y" * 5000})["t"] == "y" * 5000


class TestJsonLines:
    def test_write_and_read(self, tmp_path: Path) -> None:
        path = tmp_path / "logs" / "events.jsonl"
        events = [CustomEvent(name="a"), CustomEvent(name="b")]
        assert write_jsonl(path, events) == 2
        assert write_jsonl(path, [user("hi")]) == 1  # appends
        loaded = list(read_jsonl(path))
        assert loaded[:2] == events and loaded[2] == user("hi")
        assert write_jsonl(path, [], append=False) == 0 and list(read_jsonl(path)) == []

    def test_to_jsonl_is_lazy_lines(self) -> None:
        lines = list(to_jsonl([user("a"), user("b")]))
        assert len(lines) == 2 and all("\n" not in line for line in lines)

    def test_invalid_line_reports_number(self, tmp_path: Path) -> None:
        path = tmp_path / "x.jsonl"
        write_jsonl(path, [user("ok")])
        with path.open("a") as handle:
            handle.write('{"torn": \n')
        with pytest.raises(SerializationError, match="line 2"):
            list(read_jsonl(path))
        assert len(list(read_jsonl(path, skip_invalid=True))) == 1

    def test_newer_schema_is_never_skipped(self, tmp_path: Path) -> None:
        path = tmp_path / "x.jsonl"
        path.write_text(json.dumps({"record": "usage", "schema_version": 9, "data": {}}) + "\n")
        with pytest.raises(SchemaVersionError):
            list(read_jsonl(path, skip_invalid=True))


def test_builtin_versions() -> None:
    assert {"message", "messages", "chat_request", "chat_response", "usage", "event", "error", "run_snapshot"} <= set(
        record_versions()
    )
