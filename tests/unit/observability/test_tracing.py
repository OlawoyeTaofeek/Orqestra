"""Traces: spans built from events, the local SQLite store, the OTLP exporter, redaction and the CLI."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2
import pytest

import orqestra as oq
from orqestra.core.events import RunStarted
from orqestra.core.settings import Settings, TelemetrySettings
from orqestra.observability import OTLPExporter, Span, SpanBuilder, SQLiteTraceStore, trace
from orqestra.observability.exporters.otlp import to_otlp
from orqestra.observability.redaction import mask_secrets, scrub
from orqestra.testing import FakeProvider, Reply


def make_llm(replies: list[Any], *, priced: bool = True) -> oq.LLM:
    fake = FakeProvider(replies, prices=oq.catalog.Price(input=0.15, output=0.6)) if priced else FakeProvider(replies)
    return oq.LLM("fake:m", providers={"fake": fake}, settings=oq.Settings())


@oq.tool
def lookup(city: str) -> str:
    """Population of a city."""
    return f"{city}: 5.6 million"


def team(llm: oq.LLM) -> oq.Agent[str]:
    helper = oq.Agent(llm, name="helper", description="Looks things up.", instructions="Use lookup.", tools=[lookup])
    return oq.Agent(llm, name="lead", instructions="Ask helper.", tools=[helper.as_tool()])


TEAM_REPLIES: list[Any] = [Reply.tool("helper", input="Lagos?"), Reply.tool("lookup", city="Lagos"), "5.6 million.", "About 5.6 million."]


class Collect:
    def __init__(self) -> None:
        self.spans: list[Span] = []

    def export_spans(self, spans: Sequence[Span]) -> None:
        self.spans.extend(spans)

    def shutdown(self) -> None:
        pass


# ------------------------------------------------------------------ the tree


def test_a_team_run_is_one_trace_with_agents_model_calls_and_tools_nested_exactly(tmp_path: Path) -> None:
    llm = make_llm(list(TEAM_REPLIES))
    store = SQLiteTraceStore(tmp_path / "t.db")

    with trace(llm, store):
        result = team(llm).run("Population of Lagos?")

    [summary] = store.traces()
    spans = store.spans(summary.trace_id)
    by_name = {(span.kind, span.name): span for span in spans}
    lead, helper_tool = by_name[("agent", "lead")], by_name[("tool", "helper")]
    helper, lookup_span = by_name[("agent", "helper")], by_name[("tool", "lookup")]

    assert lead.parent_span_id is None and helper_tool.parent_span_id == lead.span_id
    assert helper.parent_span_id == helper_tool.span_id  # the specialist runs inside the tool call that asked it
    assert lookup_span.parent_span_id == helper.span_id
    assert lookup_span.attributes["arguments"] == {"city": "Lagos"} and lookup_span.attributes["output"] == "Lagos: 5.6 million"
    assert [span.kind for span in spans if span.parent_span_id == helper.span_id] == ["llm", "tool", "llm"]
    assert summary.name == "lead" and summary.status == "ok" and summary.input == "Population of Lagos?"
    assert (summary.model_calls, summary.tool_calls, summary.errors) == (4, 2, 0)
    assert summary.cost_usd == pytest.approx(result.cost_usd) and summary.unpriced_calls == 0
    assert all(span.status == "ok" and span.end_time is not None for span in spans)


def test_an_unknown_price_stays_unknown(tmp_path: Path) -> None:
    llm = make_llm(["hi"], priced=False)
    store = SQLiteTraceStore(tmp_path / "t.db")
    budget = oq.Budget(max_cost_usd=1.0, unpriced="allow")

    with trace(llm, store):
        oq.Agent(llm, name="a").run("hi", context=llm.new_context(budget=budget))

    [summary] = store.traces()
    [model] = [span for span in store.spans(summary.trace_id) if span.kind == "llm"]
    assert summary.cost_usd is None and summary.unpriced_calls == 1 and model.cost_usd is None


def test_a_plain_model_call_is_a_trace_of_its_own() -> None:
    llm = make_llm(["Hello."])
    sink = Collect()

    with trace(llm, sink):
        llm.chat("hi")

    [span] = sink.spans
    assert span.kind == "llm" and span.parent_span_id is None and span.attributes["output"] == "Hello."


def test_failed_tools_and_failed_runs_are_marked(tmp_path: Path) -> None:
    @oq.tool
    def broken() -> str:
        """Fails."""
        raise ValueError("service down")

    llm = make_llm([Reply.tool("broken"), RuntimeError("provider exploded")])
    store = SQLiteTraceStore(tmp_path / "t.db")

    with trace(llm, store), pytest.raises(Exception, match="provider exploded"):
        oq.Agent(llm, name="a", tools=[broken]).run("go")

    [summary] = store.traces()
    spans = {span.kind: span for span in store.spans(summary.trace_id) if span.kind != "llm"}
    assert summary.status == "error" and "provider exploded" in (spans["agent"].error or "")
    assert spans["tool"].status == "error" and summary.errors >= 2


def test_retries_and_approvals_are_events_on_their_span() -> None:
    error = oq.errors.RateLimitError("slow down", provider="fake")
    llm = make_llm([error, "fine"])
    sink = Collect()

    with trace(llm, sink):
        oq.Agent(llm, name="a").run("hi")

    [model] = [span for span in sink.spans if span.kind == "llm"]
    assert [event.name for event in model.events] == ["llm.retry.scheduled"] and model.attributes["attempts"] == 2


def test_closing_mid_run_exports_running_spans_as_unfinished() -> None:
    builder = SpanBuilder()
    builder.add(RunStarted(name="a", agent="a", run_id="r", trace_id="1" * 32, span_id="2" * 16))

    [span] = builder.flush()

    assert span.status == "unfinished" and span.end_time is not None and builder.open_spans == 0


# ---------------------------------------------------------------- redaction


def test_secrets_are_masked_by_name_and_by_shape_before_anything_is_stored(tmp_path: Path) -> None:
    @oq.tool
    def call_api(url: str, api_key: str) -> str:
        """Calls an API."""
        return "ok, used Authorization: Bearer abcdefghijklmnop1234567890 and sk-proj-abcdefghijklmnopqrstuvwx"

    llm = make_llm([Reply.tool("call_api", url="https://x.example", api_key="plain-secret-value"), "done"])
    store = SQLiteTraceStore(tmp_path / "t.db")

    with trace(llm, store):
        oq.Agent(llm, name="a", tools=[call_api]).run("go")

    raw = (tmp_path / "t.db").read_bytes().decode("utf-8", errors="ignore")
    assert "plain-secret-value" not in raw and "abcdefghijklmnop1234567890" not in raw and "sk-proj-abcdefghijk" not in raw
    [tool] = [span for span in store.spans(store.traces()[0].trace_id) if span.kind == "tool"]
    assert tool.attributes["arguments"] == {"url": "https://x.example", "api_key": "[REDACTED]"}


def test_secret_shapes() -> None:
    text = "keys: sk-ant-api03-abcdefghijklmnopqrstu tvly-dev-abcdefghijklmn AIzaSyA1234567890abcdefghijklmnopqrstu AKIAABCDEFGHIJKLMNOP"
    assert mask_secrets(text) == "keys: [REDACTED] [REDACTED] [REDACTED] [REDACTED]"
    assert scrub({"nested": {"Password": "x", "note": "fine"}}) == {"nested": {"Password": "[REDACTED]", "note": "fine"}}


# ------------------------------------------------------------------- OTLP


def capture(responses: list[int]) -> tuple[httpx2.MockTransport, list[httpx2.Request]]:
    seen: list[httpx2.Request] = []
    codes = iter(responses)

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(next(codes, 200), headers={"retry-after": "0"})

    return httpx2.MockTransport(handle), seen


def test_otlp_payload_carries_the_tree_and_both_attribute_vocabularies() -> None:
    llm = make_llm(list(TEAM_REPLIES))
    transport, seen = capture([200] * 20)
    exporter = OTLPExporter("http://collector.local/v1/traces", transport=transport)

    with trace(llm, exporter, capture="full"):  # a remote backend gets content only when asked for
        team(llm).run("Population of Lagos?")

    spans = [span for request in seen for span in json.loads(request.content)["resourceSpans"][0]["scopeSpans"][0]["spans"]]
    by_name = {span["name"]: span for span in spans}
    attrs = {span["name"]: {a["key"]: a["value"] for a in span["attributes"]} for span in spans}
    lead, tool, helper = by_name["invoke_agent lead"], by_name["execute_tool helper"], by_name["invoke_agent helper"]
    model = next(attrs[name] for name in attrs if name.startswith("chat "))

    assert "parentSpanId" not in lead and tool["parentSpanId"] == lead["spanId"] and helper["parentSpanId"] == tool["spanId"]
    assert len({span["traceId"] for span in spans}) == 1 and len(lead["traceId"]) == 32 and len(lead["spanId"]) == 16
    assert model["gen_ai.operation.name"] == {"stringValue": "chat"} and model["openinference.span.kind"] == {"stringValue": "LLM"}
    assert "intValue" in model["gen_ai.usage.input_tokens"] and model["gen_ai.provider.name"] == {"stringValue": "fake"}
    assert attrs["execute_tool lookup"]["input.value"] == {"stringValue": '{"city": "Lagos"}'}
    assert attrs["invoke_agent lead"]["openinference.span.kind"] == {"stringValue": "AGENT"}
    assert int(lead["endTimeUnixNano"]) >= int(lead["startTimeUnixNano"]) and lead["status"] == {"code": 1}


def test_otlp_retries_a_busy_backend_then_gives_up_without_touching_the_run() -> None:
    transport, seen = capture([503, 200])
    exporter = OTLPExporter("http://collector.local/v1/traces", transport=transport)
    span = Span(trace_id="a" * 32, span_id="b" * 16, kind="llm", name="m", start_time=datetime.now(UTC))
    exporter.export_spans([span])
    assert len(seen) == 2 and exporter.sent == 1

    refused, _ = capture([401])
    llm = make_llm(["fine"])

    with trace(llm, OTLPExporter("http://collector.local/v1/traces", transport=refused)) as tracer:
        result = oq.Agent(llm, name="a").run("hi")
        tracer.flush()
        assert tracer.failures == 1  # logged and counted

    assert result.output == "fine"


def test_presets_send_the_documented_headers_and_never_show_them(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_pt_test")
    monkeypatch.setenv("LANGSMITH_PROJECT", "desk")
    transport, seen = capture([200])
    smith = OTLPExporter.langsmith(transport=transport)
    smith.export_spans([Span(trace_id="a" * 32, span_id="b" * 16, kind="agent", name="x", start_time=datetime.now(UTC))])

    assert smith.endpoint == "https://api.smith.langchain.com/otel/v1/traces"
    assert seen[0].headers["x-api-key"] == "lsv2_pt_test" and seen[0].headers["langsmith-project"] == "desk"
    assert "lsv2" not in repr(smith)

    arize = OTLPExporter.arize(space_id="S", api_key="K", transport=capture([200])[0])
    assert arize.endpoint == "https://otlp.arize.com/v1/traces"
    monkeypatch.delenv("LANGSMITH_API_KEY")

    with pytest.raises(oq.errors.ConfigurationError, match="LANGSMITH_API_KEY"):
        OTLPExporter.langsmith()

    with pytest.raises(oq.errors.ConfigurationError, match="http"):
        OTLPExporter("collector:4318")


def test_otlp_values_are_typed() -> None:
    span = Span(trace_id="a" * 32, span_id="b" * 16, kind="llm", name="m", start_time=datetime.now(UTC),
                attributes={"model": "m", "input_tokens": 3, "cost_usd": None, "streaming": True, "hosted_tool_calls": {"web_search": 2}})
    attrs = {a["key"]: a["value"] for a in to_otlp([span])["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]}
    assert attrs["orqestra.streaming"] == {"boolValue": True} and attrs["orqestra.cost_known"] == {"boolValue": False}
    assert attrs["orqestra.hosted_tool_calls.web_search"] == {"intValue": "2"}


# ------------------------------------------------------------------ the queue


def test_a_failing_sink_never_breaks_the_run_and_others_still_receive() -> None:
    class Broken:
        def export_spans(self, spans: Sequence[Span]) -> None:
            raise OSError("disk full")

        def shutdown(self) -> None:
            raise OSError("still full")

    good = Collect()
    llm = make_llm(["fine"])

    with trace(llm, Broken(), good) as tracer:
        result = oq.Agent(llm, name="a").run("hi")
        tracer.flush()

    assert result.output == "fine" and len(good.spans) == 2 and tracer.failures >= 1


def test_a_full_queue_drops_and_counts() -> None:
    from orqestra.observability.queue import SpanQueue

    sink = Collect()
    queue = SpanQueue([sink], max_queue=2)
    spans = [Span(trace_id="a" * 32, span_id=f"{i:016x}", kind="tool", name="t", start_time=datetime.now(UTC)) for i in range(1, 6)]
    queue._closed = False
    queue.put(spans)
    queue.close()

    assert queue.dropped + len(sink.spans) == 5 and len(sink.spans) >= 2


# ----------------------------------------------------------------- settings


def test_trace_takes_its_sinks_from_settings(tmp_path: Path) -> None:
    settings = Settings(telemetry=TelemetrySettings(sqlite_path=str(tmp_path / "x.db")))
    llm = make_llm(["hi"])

    with trace(llm, settings=settings) as tracer:
        oq.Agent(llm, name="a").run("hi")

    assert [type(sink).__name__ for sink in tracer.sinks] == ["SQLiteTraceStore"]
    assert SQLiteTraceStore(tmp_path / "x.db").traces()[0].name == "a"

    off = trace(llm, settings=Settings(telemetry=TelemetrySettings(enabled=False)))
    assert off.sinks == []
    off.close()

    with pytest.raises(oq.errors.ConfigurationError, match="otlp_endpoint"):
        trace(llm, settings=Settings(telemetry=TelemetrySettings(exporters=("otlp",))))

    with pytest.raises(oq.errors.FeatureNotBuiltError):
        trace(llm, settings=Settings(telemetry=TelemetrySettings(exporters=("cloud",))))


# ---------------------------------------------------------------------- CLI


def test_the_cli_lists_and_shows_traces(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    from orqestra.cli.main import main

    monkeypatch.setenv("COLUMNS", "220")

    llm = make_llm(list(TEAM_REPLIES))
    db = tmp_path / "t.db"

    with trace(llm, SQLiteTraceStore(db)):
        team(llm).run("Population of Lagos?")

    trace_id = SQLiteTraceStore(db).traces()[0].trace_id

    assert main(["traces", "--db", str(db)]) == 0
    listed = capsys.readouterr().out
    assert trace_id[:8] in listed and "lead" in listed

    assert main(["traces", "show", trace_id[:6], "--db", str(db)]) == 0
    shown = capsys.readouterr().out
    assert "▶ lead" in shown and "⚙ helper" in shown and "▶ helper" in shown and "⚙ lookup" in shown and "Lagos: 5.6 million" in shown

    assert main(["traces", "show", "ffff", "--db", str(db)]) == 1
