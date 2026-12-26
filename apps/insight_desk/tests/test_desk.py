"""Insight Desk end to end, offline: a scripted model, a fake data server, code run in a subprocess sandbox."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx2
import pytest
from insight_desk import Desk, DeskConfig, draft_of
from insight_desk.catalog import country_code

import orqestra as oq
from orqestra.core.events import Event, ToolCompleted
from orqestra.testing import FakeProvider, Reply

CHART = "mobile-cellular-subscriptions-per-100-people"
VALUES = {"NGA": {2015: 81.6, 2020: 99.1, 2024: 103.4}, "KEN": {2015: 80.1, 2020: 114.2, 2024: 128.7}, "GHA": {2015: 128.0, 2024: 140.2}}
NAMES = {"NGA": "Nigeria", "KEN": "Kenya", "GHA": "Ghana"}


def csv_text() -> str:
    rows = ["entity,code,year,it_cel_sets_p2"]
    rows += [f"{NAMES[code]},{code},{year},{value}" for code, years in VALUES.items() for year, value in years.items()]
    rows.append("Kenya,KEN,2010,")  # a gap: no value that year
    return "\n".join(rows) + "\n"


META = {"chart": {"title": "Mobile phone subscriptions per 100 people"}, "columns": {"it_cel_sets_p2": {"citationShort": "ITU via World Bank (2026)"}}}


class DataServer:
    def __init__(self) -> None:
        self.requests: list[str] = []
        self.down = False

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request.url.path)

        if self.down:
            raise httpx2.ConnectError("no network")

        if request.url.path == f"/grapher/{CHART}.csv":
            return httpx2.Response(200, text=csv_text())

        if request.url.path == f"/grapher/{CHART}.metadata.json":
            return httpx2.Response(200, json=META)

        return httpx2.Response(404)


BRIEF: dict[str, Any] = {
    "title": "Kenya's mobile lead",
    "summary": "Kenya overtook Nigeria on mobile subscriptions after 2015.",
    "findings": [
        {"statement": "Kenya reached 128.7 subscriptions per 100 people in 2024.", "country": "KEN", "indicator": "mobile_subscriptions", "year": 2024, "value": 128.7},
        {"statement": "Nigeria had 103.4 per 100 people in 2024.", "country": "NGA", "indicator": "mobile_subscriptions", "year": 2024, "value": 103.4},
        {"statement": "Nigeria had 95 in 2015.", "country": "NGA", "indicator": "mobile_subscriptions", "year": 2015, "value": 95.0},
    ],
    "method": "Change from 2015 to 2024, computed in Python.",
    "caveats": ["Subscriptions are not people: one person can have several SIMs."],
    "charts": ["mobile_subscriptions"],
}

PROGRAM = """
import csv
rows = list(csv.DictReader(open('mobile_subscriptions.csv')))
for code in ('KEN', 'NGA'):
    mine = {int(r['year']): float(r['value']) for r in rows if r['code'] == code}
    print(code, round(mine[2024] - mine[2015], 1))
"""


def desk(home: Path, replies: list[Any], server: DataServer) -> tuple[Desk, FakeProvider]:
    fake = FakeProvider(replies, prices=oq.catalog.Price(input=0.15, output=0.6))
    llm = oq.LLM("fake:m", providers={"fake": fake}, settings=oq.Settings())
    http = httpx2.Client(transport=httpx2.MockTransport(server.handle))
    return Desk(DeskConfig(home=home, sandbox="subprocess", traces=home / "traces.db"), llm=llm, http=http), fake


def test_a_question_is_answered_from_real_shaped_data_paused_for_approval_and_published_once(tmp_path: Path) -> None:
    server = DataServer()
    first, _ = desk(
        tmp_path,
        [
            Reply.tool("data_scout", input="Mobile subscriptions, Nigeria and Kenya, 2015-2024"),
            Reply.tool("list_indicators", topic="digital"),
            Reply.tool("fetch_indicator", indicator="mobile_subscriptions", countries=["Nigeria", "KEN"], start_year=2015, end_year=2024),
            "Saved mobile_subscriptions.csv (KEN 80.1 -> 128.7, NGA 81.6 -> 103.4).",
            Reply.tool("analyst", input="Change 2015 to 2024 for KEN and NGA"),
            Reply.tool("run_python", code=PROGRAM),
            "KEN +48.6, NGA +21.8.",
            Reply.tool("publish_brief", brief=BRIEF),
        ],
        server,
    )
    seen: list[Event] = []

    outcome = first.ask("Who is ahead on mobile phones?", ["NGA", "KEN"], (2015, 2024), run_id="q-test", on_event=seen.append)

    # paused: nothing published, the draft is checked against the saved data
    assert outcome.status == "paused" and outcome.brief is None and not (tmp_path / "published").exists()
    assert outcome.draft is not None and [c.status for c in outcome.checks] == ["matches", "matches", "differs"]
    assert outcome.checks[2].actual == 81.6  # the real 2015 value, not the 95 the model wrote
    saved = (tmp_path / "runs" / "q-test" / "data" / "mobile_subscriptions.csv").read_text(encoding="utf-8")
    assert saved.splitlines()[0] == "country,code,year,value" and "Ghana" not in saved and "2010" not in saved
    printed = next(e for e in seen if isinstance(e, ToolCompleted) and e.tool_name == "run_python")
    assert "KEN 48.6" in (printed.result_preview or "") and "NGA 21.8" in (printed.result_preview or "")
    [waiting] = first.runs(status="paused")[0].pending
    assert draft_of(waiting) is not None and draft_of(waiting).title == "Kenya's mobile lead"  # type: ignore[union-attr]
    first.close()

    # later, a fresh desk (a new process): the person approves, the brief is published once and the run finishes
    second, fake = desk(tmp_path, [], server)  # publishing ends the run: the model is not asked again
    done = second.decide("q-test", {waiting.approval_id: True})

    assert done.status == "completed" and done.brief is not None and done.brief.title == "Kenya's mobile lead"
    markdown = (tmp_path / "published" / "q-test.md").read_text(encoding="utf-8")
    assert "DIFFERS from the data" in markdown and markdown.count("checked against the data") == 2
    assert fake.requests == []
    [published] = second.published()
    assert published.run_id == "q-test" and [c.status for c in published.checks] == ["matches", "matches", "differs"]
    assert [run.status for run in second.runs()] == ["completed"]

    # the traces: one per part of the run (before the pause, after the decision), each a tree
    parts = second.traces.traces(run_id="q-test")
    assert len(parts) == 2 and all(part.run_id == "q-test" for part in parts)
    names = {(span.kind, span.name) for part in parts for span in second.traces.spans(part.trace_id)}
    assert {("agent", "editor"), ("agent", "data_scout"), ("agent", "analyst"), ("tool", "fetch_indicator"), ("tool", "run_python"), ("tool", "publish_brief")} <= names
    assert parts[0].model_calls == 0 and parts[1].cost_usd is not None  # publishing ended the run: no model call after it
    second.close()


def test_with_no_connection_the_saved_copy_is_used_and_labelled(tmp_path: Path) -> None:
    server = DataServer()
    first, _ = desk(tmp_path, [], server)
    first.data.series("mobile_subscriptions", ["GHA"], 2015, 2024)  # downloaded once
    first.close()

    server.down = True
    os.utime(tmp_path / "cache" / f"{CHART}.csv", (0, 0))  # pretend the copy is old, so the desk tries the network first
    second, _ = desk(tmp_path, [], server)
    folder = second.folder("q-offline") / "data"
    folder.mkdir(parents=True)
    output = asyncio.run(second._fetch_indicator(folder).invoke({"indicator": "mobile_subscriptions", "countries": ["GHA"], "start_year": 2015, "end_year": 2024}))

    assert output.content["data"] == "saved copy (download failed)" and output.content["countries"]["GHA"]["latest"] == [2024, 140.2]
    assert (folder / "mobile_subscriptions.csv").is_file()
    second.close()


def test_a_declined_brief_is_not_published_and_the_desk_still_answers(tmp_path: Path) -> None:
    server = DataServer()
    first, _ = desk(tmp_path, [Reply.tool("publish_brief", brief={**BRIEF, "caveats": None})], server)  # null: as models send it
    waiting = first.ask("Mobile phones?", ["KEN"], run_id="q-no").pending[0]
    first.close()

    answer = json.dumps({**BRIEF, "caveats": ["Not published: the reviewer declined."]})
    second, fake = desk(tmp_path, [answer], server)
    done = second.decide("q-no", {waiting.approval_id: oq.ApprovalDecision(decision="rejected", reason="Check the 2015 figure.")})

    assert done.status == "completed" and done.brief is not None and "Not published" in done.brief.caveats[0]
    assert not (tmp_path / "published" / "q-no.md").exists() and second.published() == []
    assert "Check the 2015 figure." in str(fake.requests[0].messages[-1].content)
    second.close()


def test_countries_are_read_by_code_or_name_and_unknown_ones_are_refused() -> None:
    assert [country_code(v) for v in ("NGA", "Kenya", "ivory coast", "drc")] == ["NGA", "KEN", "CIV", "COD"]

    with pytest.raises(ValueError, match="ISO3"):
        country_code("Atlantis")


def test_run_ids_cannot_escape_the_home_folder(tmp_path: Path) -> None:
    home, _ = desk(tmp_path, [], DataServer())

    with pytest.raises(ValueError, match="run id"):
        home.folder("../../etc")

    home.close()


def test_the_live_timeline_shows_agents_tools_and_the_pause() -> None:
    from insight_desk.live import describe

    from orqestra.core.events import ApprovalRequested, RunPaused, StepStarted, ToolCompleted, ToolRequested

    lines = [
        describe(StepStarted(step_type="agent", name="data_scout", agent="data_scout")),
        describe(ToolRequested(call_id="c1", tool_name="fetch_indicator", arguments={"indicator": "inflation"}, agent="data_scout")),
        describe(ToolCompleted(call_id="c1", tool_name="fetch_indicator", result_preview="{...}", duration_ms=420.0, agent="data_scout")),
        describe(ToolRequested(call_id="c2", tool_name="analyst", arguments={"input": "growth please"}, agent="editor")),
        describe(ApprovalRequested(approval_id="a1", tool_name="publish_brief", agent="editor")),
        describe(RunPaused(approval_id="a1", agent="editor")),
    ]

    assert [(line.icon, line.agent, line.text) for line in lines if line is not None] == [
        ("🛰️", "data_scout", "starts work"),
        ("⚙️", "data_scout", "calls fetch_indicator"),
        ("✅", "data_scout", "fetch_indicator done (0.4s)"),
        ("🧮", "editor", "asks analyst"),
        ("✋", "editor", "asks a person to approve publish_brief"),
        ("⏸️", "editor", "paused: waiting for your decision (saved; safe to close the app)"),
    ]
    assert lines[3] is not None and lines[3].detail == "growth please"
