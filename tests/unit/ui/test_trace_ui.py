"""The local trace UI: its JSON API over a real recorded trace, and its guards."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import orqestra as oq
from orqestra.observability import SQLiteTraceStore, trace
from orqestra.testing import FakeProvider, Reply
from orqestra.ui import TraceServer
from orqestra.ui.views import trace_view


def make_llm(replies: list[Any]) -> oq.LLM:
    fake = FakeProvider(replies, prices=oq.catalog.Price(input=0.15, output=0.6))
    return oq.LLM("fake:m", providers={"fake": fake}, settings=oq.Settings())


@oq.tool
def find_order(order_id: str) -> dict[str, Any]:
    """Look an order up."""
    return {"order_id": order_id, "total_ngn": 18500, "status": "delivered"}


@oq.tool(needs_approval=True, side_effects=True)
def refund(order_id: str, amount_ngn: int) -> str:
    """Refund an order."""
    return f"Refunded NGN {amount_ngn:,} on {order_id}."


def record_team(store: SQLiteTraceStore, db: Path) -> str:
    """A triage agent hands off to billing, which looks the order up and asks to refund (paused for approval), then
    another process approves it. Returns the run id."""
    replies: list[Any] = [Reply.tool("transfer_to_billing", reason="refund"), Reply.tool("find_order", order_id="5521"),
                          Reply.tool("refund", order_id="5521", amount_ngn=18500)]

    def build(llm: oq.LLM) -> oq.Agent[str]:
        billing = oq.Agent(llm, name="billing", description="Refunds.", tools=[find_order, refund],
                           checkpointer=oq.stores.SQLiteCheckpointer(db), idempotency=oq.stores.SQLiteIdempotencyStore(db))
        return oq.Agent(llm, name="triage", handoffs=[billing], checkpointer=oq.stores.SQLiteCheckpointer(db),
                        idempotency=oq.stores.SQLiteIdempotencyStore(db))

    llm = make_llm(replies)

    with trace(llm, store, project="shop", environment="test", tags=["refund"]):
        paused = build(llm).run("Order 5521 arrived cracked. Money back please.", run_id="r1", session="cust-7")

    [waiting] = paused.pending_approvals
    later = make_llm(["Refund of NGN 18,500 sent."])

    with trace(later, store, project="shop"):
        build(later).resume("r1", approvals={waiting.approval_id: True})

    return "r1"


@pytest.fixture
def served(tmp_path: Path) -> Iterator[tuple[TraceServer, SQLiteTraceStore]]:
    store = SQLiteTraceStore(tmp_path / "traces.db")
    record_team(store, tmp_path / "runs.db")
    server = TraceServer(store, port=0).start()
    yield server, store
    server.stop()


def get(server: TraceServer, path: str, *, host: str | None = None) -> tuple[int, Any]:
    request = urllib.request.Request(server.url + path, headers={"Host": host} if host else {})

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            body = response.read()
            kind = response.headers["Content-Type"]
            return response.status, json.loads(body) if "json" in kind else body.decode()
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def post(server: TraceServer, path: str, body: Any, *, origin: str | None = None, kind: str = "application/json") -> tuple[int, Any]:
    headers = {"Content-Type": kind, **({"Origin": origin} if origin else {})}
    request = urllib.request.Request(server.url + path, data=json.dumps(body).encode(), headers=headers, method="POST")

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_the_page_is_served_offline_with_a_strict_policy(served: tuple[TraceServer, SQLiteTraceStore]) -> None:
    server, _ = served

    with urllib.request.urlopen(server.url + "/", timeout=10) as response:
        page = response.read().decode()
        policy = response.headers["Content-Security-Policy"]

    assert "<title>Orqestra Traces</title>" in page
    assert "https://" not in page.split("<script>")[0]  # no remote fonts or styles: works with no connection
    assert "default-src 'none'" in policy and "connect-src 'self'" in policy and "frame-ancestors 'none'" in policy


def test_projects_traces_and_sessions_come_from_the_store(served: tuple[TraceServer, SQLiteTraceStore]) -> None:
    server, _ = served

    status, projects = get(server, "/api/projects")
    assert status == 200 and [p["name"] for p in projects] == ["shop"] and projects[0]["environment"] == "test"

    status, rows = get(server, "/api/traces?project=shop")
    assert status == 200 and len(rows) == 2  # the paused part and the resumed part
    assert {row["status"] for row in rows} == {"paused", "ok"}
    assert all(row["project"] == "shop" for row in rows)

    assert [row["status"] for row in get(server, "/api/traces?project=shop&status=paused")[1]] == ["paused"]
    assert len(get(server, "/api/traces?project=shop&q=cracked")[1]) == 2  # the resumed part sends the whole conversation
    assert [row["status"] for row in get(server, "/api/traces?project=shop&q=18%2C500%20sent")[1]] == ["ok"]
    assert get(server, "/api/traces?project=shop&q=nothing-like-this")[1] == []

    status, sessions = get(server, "/api/sessions?project=shop")
    assert status == 200 and sessions[0]["session_id"] == "cust-7"


def test_a_trace_shows_agents_model_calls_tools_handoffs_and_the_approval(served: tuple[TraceServer, SQLiteTraceStore]) -> None:
    server, store = served
    paused = next(row for row in get(server, "/api/traces?project=shop")[1] if row["status"] == "paused")

    status, view = get(server, "/api/traces/" + paused["trace_id"][:10])
    assert status == 200
    spans = view["spans"]
    kinds = [span["kind"] for span in spans]
    assert {"agent", "model", "tool", "handoff", "approval"} <= set(kinds)

    by_id = {span["id"]: span for span in spans}
    for span in spans:
        assert span["parent"] is None or span["parent"] in by_id  # every parent is in the trace

    handoff = next(span for span in spans if span["kind"] == "handoff")
    assert handoff["name"] == "handoff to billing"

    approval = next(span for span in spans if span["kind"] == "approval")
    assert approval["status"] == "paused" and approval["input"][0]["json"]["tool_name"] == "refund"
    assert approval["input"][0]["json"]["arguments"] == {"order_id": "5521", "amount_ngn": 18500}

    model = next(span for span in spans if span["kind"] == "model")
    assert [m["role"] for m in model["input"]][-1] == "user" and model["output"][0]["call"]["name"] == "transfer_to_billing"

    tool = next(span for span in spans if span["kind"] == "tool" and span["name"] == "find_order")
    assert tool["input"][0]["json"] == {"order_id": "5521"} and tool["output"][0]["json"]["total_ngn"] == 18500

    resumed = next(row for row in get(server, "/api/traces?project=shop")[1] if row["status"] == "ok")
    decided = [span for span in trace_view(store, resumed["trace_id"])["spans"] if span["kind"] == "approval"]
    assert decided and decided[0]["attributes"]["decision"] == "approved" and decided[0]["status"] == "ok"


def test_stats_add_up(served: tuple[TraceServer, SQLiteTraceStore]) -> None:
    server, _ = served
    status, stats = get(server, "/api/stats?project=shop")

    assert status == 200 and stats["traces"] == 2 and stats["errors"] == 0
    assert stats["models"][0]["name"] == "fake:m" and stats["models"][0]["calls"] == 4
    assert {tool["name"] for tool in stats["tools"]} >= {"find_order", "refund"}
    assert stats["cost_usd"] == pytest.approx(sum(row["cost_usd"] for row in stats["models"]))


def test_scores_are_saved_from_the_page_and_refused_from_elsewhere(served: tuple[TraceServer, SQLiteTraceStore]) -> None:
    server, store = served
    trace_id = get(server, "/api/traces")[1][0]["trace_id"]

    status, score = post(server, f"/api/traces/{trace_id}/scores", {"name": "helpful", "value": True, "comment": "clear"}, origin=server.url)
    assert status == 201 and score["source"] == "human" and store.scores(trace_id)[0].value is True

    assert post(server, f"/api/traces/{trace_id}/scores", {"name": "x", "value": 1}, origin="https://evil.example")[0] == 403
    assert post(server, f"/api/traces/{trace_id}/scores", {"name": "x", "value": 1}, kind="text/plain")[0] == 415
    assert post(server, f"/api/traces/{trace_id}/scores", {"name": "x", "value": {"nested": 1}})[0] == 400
    assert post(server, "/api/traces/nope/scores", {"name": "x", "value": 1})[0] == 404
    assert len(store.scores(trace_id)) == 1


def test_unknown_hosts_and_paths_are_refused(served: tuple[TraceServer, SQLiteTraceStore]) -> None:
    server, _ = served

    assert get(server, "/api/health", host="attacker.example")[0] == 421  # DNS rebinding
    assert get(server, "/api/nothing")[0] == 404
    assert get(server, "/api/traces/ffffffff")[0] == 404
    status, health = get(server, "/api/health")
    assert status == 200 and health["ok"] is True and health["version"]


def test_the_version_changes_when_a_trace_is_written(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "t.db")
    before = store.version()
    llm = make_llm(["hi"])

    with trace(llm, store):
        oq.Agent(llm, name="bot").run("hello")

    assert store.version() != before


def test_a_running_trace_counts_its_time_up_to_now(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta

    from orqestra.observability.spans import Span
    from orqestra.ui.views import stats_view, trace_row, trace_view

    store = SQLiteTraceStore(tmp_path / "t.db")
    started = datetime.now(UTC) - timedelta(seconds=5)
    store.export_spans([
        Span(trace_id="a" * 32, span_id="1" * 16, kind="agent", name="lead", start_time=started, attributes={"project": "p"}),
        Span(trace_id="a" * 32, span_id="2" * 16, parent_span_id="1" * 16, kind="llm", name="m", status="ok",
             start_time=started, end_time=started + timedelta(milliseconds=10)),
    ])

    [summary] = store.traces()
    row, view = trace_row(summary), trace_view(store, summary.trace_id)

    assert summary.status == "running" and row["duration_ms"] >= 5_000
    assert next(s for s in view["spans"] if s["kind"] == "agent")["duration_ms"] >= 5_000
    assert stats_view(store)["latency_ms"]["p50"] is None  # a trace still going is no latency sample yet
