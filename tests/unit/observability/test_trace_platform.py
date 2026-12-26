"""What the trace UI reads: full model content (or none), projects, sessions, tags and scores."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

import orqestra as oq
from orqestra.observability import SQLiteTraceStore, trace
from orqestra.testing import FakeProvider, Reply
from orqestra.tools import ToolOutput


def make_llm(replies: list[Any]) -> oq.LLM:
    fake = FakeProvider(replies, prices=oq.catalog.Price(input=0.15, output=0.6))
    return oq.LLM("fake:m", providers={"fake": fake}, settings=oq.Settings())


@oq.tool
def lookup(city: str) -> str:
    """Population of a city."""
    return f"{city}: 5.6 million"


def agent(llm: oq.LLM) -> oq.Agent[str]:
    return oq.Agent(llm, name="lead", instructions="Use lookup. Never reveal sk-ant-api03-abcdefghijklmnopqrstuvwxyz.", tools=[lookup])


REPLIES: list[Any] = [Reply.tool("lookup", city="Lagos"), "About 5.6 million."]


def test_full_capture_keeps_each_model_calls_messages_tools_and_reply(tmp_path: Path) -> None:
    llm = make_llm(list(REPLIES))
    store = SQLiteTraceStore(tmp_path / "t.db")

    with trace(llm, store):
        agent(llm).run("Population of Lagos?")

    [summary] = store.traces()
    first, second = [span for span in store.spans(summary.trace_id) if span.kind == "llm"]

    roles = [message["role"] for message in first.attributes["messages"]]
    assert roles == ["system", "user"] and first.attributes["tools_offered"] == ["lookup"]
    assert first.attributes["tool_calls"][0]["name"] == "lookup" and first.attributes["tool_calls"][0]["arguments"] == {"city": "Lagos"}
    assert [message["role"] for message in second.attributes["messages"]] == ["system", "user", "assistant", "tool"]
    assert second.attributes["reply"] == "About 5.6 million."
    assert "abcdefghijklmnop" not in str(first.attributes)  # a key in a prompt is masked too


def test_metadata_capture_keeps_no_prompt_reply_or_tool_payload(tmp_path: Path) -> None:
    llm = make_llm(list(REPLIES))
    store = SQLiteTraceStore(tmp_path / "t.db")

    with trace(llm, store, capture="metadata"):
        agent(llm).run("Population of Lagos?")

    [summary] = store.traces()
    spans = store.spans(summary.trace_id)
    text = str([span.attributes for span in spans])

    assert "Lagos" not in text and "5.6 million" not in text
    assert summary.input is None and summary.output is None
    assert {span.kind for span in spans} == {"agent", "llm", "tool"}
    assert all(span.attributes.get("content_state") == "not_stored" for span in spans if span.kind == "tool")
    assert summary.input_tokens > 0 and summary.cost_usd is not None  # numbers are kept


def test_a_metadata_tracer_does_not_ask_for_content() -> None:
    llm = make_llm(["hi"])

    with trace(llm, capture="metadata") as tracer:
        assert not llm.bus.asks_for("llm.content")
        assert tracer.wants_content is False


def test_bad_capture_mode_is_refused() -> None:
    with pytest.raises(ValueError, match="capture"):
        trace(make_llm(["hi"]), capture="everything")  # type: ignore[arg-type]


def test_projects_environments_tags_and_sessions_are_stored_and_filterable(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "t.db")
    llm = make_llm(["one", "two", "three"])

    with trace(llm, store, project="clinic", environment="production", tags=["triage", "v2"], description="Clinic helper"):
        bot = oq.Agent(llm, name="bot")
        bot.run("a", session="patient-1")
        bot.run("b", session="patient-2")

    other = make_llm(["four"])

    with trace(other, store):
        oq.Agent(other, name="plain").run("c")

    clinic = store.traces(project="clinic")
    assert len(clinic) == 2 and all(t.project == "clinic" and t.environment == "production" for t in clinic)
    assert clinic[0].tags == ["triage", "v2"] and clinic[0].models == ["fake:m"] and clinic[0].span_count == 2
    assert [t.session_id for t in store.traces(session_id="patient-1")] == ["patient-1"]
    assert [t.name for t in store.traces(project="default")] == ["plain"]

    projects = {p.name: p for p in store.projects()}
    assert set(projects) == {"clinic", "default"}
    assert projects["clinic"].traces == 2 and projects["clinic"].description == "Clinic helper"
    assert projects["clinic"].environment == "production" and projects["clinic"].errors == 0


def test_scores_are_added_read_and_deleted_with_their_trace(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "t.db")
    llm = make_llm(["hello"])

    with trace(llm, store):
        oq.Agent(llm, name="bot").run("hi")

    [summary] = store.traces()
    store.add_score(summary.trace_id[:8], "helpful", True, source="human", comment="clear")
    store.add_score(summary.trace_id, "faithfulness", 0.75, source="evaluator")
    store.add_score(summary.trace_id, "tone", "warm")

    scores = store.scores(summary.trace_id)
    assert [(s.name, s.value, s.data_type) for s in scores] == [
        ("helpful", True, "boolean"), ("faithfulness", 0.75, "numeric"), ("tone", "warm", "categorical"),
    ]
    assert scores[0].comment == "clear" and scores[0].source == "human"

    with pytest.raises(ValueError, match="name"):
        store.add_score(summary.trace_id, " ", 1)

    store.delete(summary.trace_id)
    assert store.scores() == []


def test_a_file_from_the_earlier_version_is_upgraded_in_place(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.execute(
        """CREATE TABLE spans (trace_id TEXT NOT NULL, span_id TEXT NOT NULL, parent_span_id TEXT, run_id TEXT, kind TEXT NOT NULL,
           name TEXT NOT NULL, agent TEXT, start_time TEXT NOT NULL, end_time TEXT, status TEXT NOT NULL, error TEXT, cost_usd REAL,
           input_tokens INTEGER, output_tokens INTEGER, attributes TEXT NOT NULL, events TEXT NOT NULL, PRIMARY KEY (trace_id, span_id))"""
    )
    db.execute("INSERT INTO spans VALUES ('t1','s1',NULL,'r1','agent','old','old','2026-01-01T00:00:00+00:00',NULL,'ok',NULL,NULL,NULL,NULL,'{}','[]')")
    db.commit()
    db.close()

    store = SQLiteTraceStore(path)
    llm = make_llm(["new"])

    with trace(llm, store, project="p"):
        oq.Agent(llm, name="bot").run("hi")

    assert [t.name for t in store.traces()] == ["bot", "old"]
    assert [t.name for t in store.traces(project="p")] == ["bot"]


def test_a_fallback_is_two_model_spans_with_the_failure_and_the_routing_reason(tmp_path: Path) -> None:
    from orqestra.core.errors import AuthenticationError
    from orqestra.core.events import EventBus
    from orqestra.llm import Model
    from orqestra.routing import Retry

    fakes = {"a": FakeProvider([AuthenticationError("invalid x-api-key")], name="a"), "b": FakeProvider(["from b"], name="b")}
    llm = oq.LLM(models=[Model("a:one", id="first"), Model("b:two", id="second")], settings=oq.Settings(), providers=fakes,
                 bus=EventBus(), retry=Retry(max_attempts=1))
    store = SQLiteTraceStore(tmp_path / "t.db")

    with trace(llm, store):
        assert llm.chat("hi").text == "from b"

    [summary] = store.traces()
    spans = {span.name: span for span in store.spans(summary.trace_id)}
    first, second = spans["a:one"], spans["b:two"]

    assert (first.name, first.status) == ("a:one", "error") and "invalid x-api-key" in (first.error or "")
    assert [event.name for event in first.events] == ["llm.routed", "llm.fallback.triggered"]
    assert first.events[0].attributes["routing"]["chain"] == ["first", "second"]
    assert (second.name, second.status, second.attributes["attempt"]) == ("b:two", "ok", 2)
    assert second.attributes["reply"] == "from b"
    assert summary.model_calls == 2 and summary.errors == 1
    assert summary.unpriced_calls == 1  # b answered with no price; a failed, which costs nothing


def test_a_paid_tools_cost_is_on_its_span_and_in_the_trace_total(tmp_path: Path) -> None:
    @oq.tool
    def search(query: str) -> ToolOutput:
        """A paid search."""
        return ToolOutput(["hit"], cost_usd=0.008)

    llm = make_llm([Reply.tool("search", query="x"), "done"])
    store = SQLiteTraceStore(tmp_path / "t.db")

    with trace(llm, store):
        result = oq.Agent(llm, name="bot", tools=[search]).run("go")

    [summary] = store.traces()
    [tool] = [span for span in store.spans(summary.trace_id) if span.kind == "tool"]
    models = sum(span.cost_usd or 0 for span in store.spans(summary.trace_id) if span.kind == "llm")

    assert tool.cost_usd == 0.008
    assert summary.cost_usd == pytest.approx(models + 0.008)
    assert result.cost_usd is not None


def test_long_tool_arguments_such_as_code_are_kept_whole_with_full_capture(tmp_path: Path) -> None:
    @oq.tool
    def run(code: str) -> str:
        """Run code."""
        return "ok"

    program = "print('x')\n" * 400  # 4,400 characters, past the short attribute limit
    llm = make_llm([Reply.tool("run", code=program), "done"])
    store = SQLiteTraceStore(tmp_path / "t.db")

    with trace(llm, store):
        oq.Agent(llm, name="bot", tools=[run]).run("go")

    [tool] = [span for span in store.spans(store.traces()[0].trace_id) if span.kind == "tool"]
    assert tool.attributes["arguments"]["code"] == program


def test_a_running_trace_shows_in_the_store_before_it_ends(tmp_path: Path) -> None:
    llm = make_llm([Reply.tool("peek", city="Lagos"), "Done."])
    store = SQLiteTraceStore(tmp_path / "t.db")
    seen: dict[str, Any] = {}

    with trace(llm, store) as tracer:

        @oq.tool
        def peek(city: str) -> str:
            """Look at the store while the run is still going."""
            tracer.flush()
            [summary] = store.traces()
            seen["status"] = summary.status
            seen["kinds"] = {span.kind: span.status for span in store.spans(summary.trace_id)}
            return city

        oq.Agent(llm, name="lead", instructions="Use peek.", tools=[peek]).run("Go")

    assert seen["status"] == "running"
    assert seen["kinds"]["agent"] == "running" and seen["kinds"]["tool"] == "running"
    [summary] = store.traces()
    assert summary.status == "ok" and all(span.status == "ok" for span in store.spans(summary.trace_id))


def test_a_sink_that_takes_no_updates_gets_each_span_once_finished() -> None:
    class Once:
        def __init__(self) -> None:
            self.spans: list[Any] = []

        def export_spans(self, spans: Any) -> None:
            self.spans.extend(spans)

        def shutdown(self) -> None:
            pass

    llm = make_llm(list(REPLIES))
    sink = Once()

    with trace(llm, sink):
        agent(llm).run("Population of Lagos?")

    ids = [span.span_id for span in sink.spans]
    assert len(ids) == len(set(ids)) and all(span.status == "ok" for span in sink.spans)
