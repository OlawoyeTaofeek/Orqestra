"""The whole desk offline: scripted models, fake web search and data downloads, real Python, real traces."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx2
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from market_entry import DeskConfig, MarketEntryDesk
from market_entry.guards import RedactContacts

import orqestra as oq
from orqestra.messages import Citation
from orqestra.testing import FakeProvider, Reply
from orqestra.tools import ToolOutput
from orqestra.ui.views import trace_view

CSV = "entity,code,year,it_net_user_zs\nKenya,KEN,2021,35.0\nKenya,KEN,2022,40.0\nGhana,GHA,2021,58.0\nGhana,GHA,2022,69.8\nNigeria,NGA,2022,45.5\n"
META = {"columns": {"it_net_user_zs": {"citationShort": "ITU (2024)"}}, "chart": {"citation": "ITU"}}


def owid() -> httpx2.Client:
    def handle(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith(".metadata.json"):
            return httpx2.Response(200, json=META)
        return httpx2.Response(200, text=CSV)

    return httpx2.Client(transport=httpx2.MockTransport(handle))


@oq.tool
def web_search(query: str) -> ToolOutput:
    """Search the web."""
    hits = [{"title": f"Result for {query}", "url": "https://example.org/a", "snippet": "The central bank licenses payment providers."}]
    return ToolOutput(hits, sources=[Citation(title=hits[0]["title"], url=hits[0]["url"])], untrusted=True)


@oq.tool
def read_page(url: str) -> str:
    """Read a page."""
    return "page text"


MEMO = {
    "title": "Kenya or Ghana for a Lagos payments startup",
    "question": "Which market first?",
    "recommendation": "Enter Ghana first: higher internet use and a clear licence path.",
    "markets": [
        {"country": "GHA", "attractiveness": 4, "summary": "Connected and growing.", "regulation": "Bank of Ghana PSP licence.",
         "competition": "MTN MoMo leads.", "entry_mode": "Licensed partner first.",
         "key_numbers": [{"indicator": "internet_users", "country": "GHA", "year": 2022, "value": 69.8}]},
        {"country": "KEN", "attractiveness": 3, "summary": "M-Pesa dominates.", "regulation": "CBK licence.",
         "competition": "M-Pesa.", "entry_mode": "Niche B2B.",
         "key_numbers": [{"indicator": "internet_users", "country": "KEN", "year": 2022, "value": 41.0}]},
    ],
    "risks": ["Cedi depreciation."],
    "next_steps": ["Talk to two licensed partners."],
    "sources": [{"title": "Result", "url": "https://example.org/a"}],
    "local_language": "Swahili",
    "local_summary": "Ingia Ghana kwanza.",
}

QUANT = "import csv\nrows=list(csv.DictReader(open('internet_users.csv')))\nprint(sorted((r['code'], r['year'], r['value']) for r in rows if r['year']=='2022'))"


def desk(tmp_path: Path) -> tuple[MarketEntryDesk, dict[str, FakeProvider]]:
    lead = [
        Reply.tool("macro_analyst", input="Payments startup; KEN and GHA; 2015-2025."),
        Reply.tool("regulation_researcher", input="Payment licences in Kenya and Ghana."),
        Reply.tool("competition_researcher", input="Payment competitors in Kenya and Ghana."),
        Reply.tool("risk_reviewer", draft_memo=json.dumps(MEMO), evidence="GHA 2022 internet_users 69.8 (https://example.org/a)"),
        Reply.tool("localizer", language="Swahili", text="Enter Ghana first."),
        Reply.tool("publish_memo", memo=MEMO),
    ]
    worker = [
        Reply.tool("data_scout", input="internet_users for KEN, GHA, 2015-2025"),
        Reply.tool("fetch_indicator", indicator="internet_users", countries=["Kenya", "GHA"], start_year=2015, end_year=2025),
        "Saved internet_users.csv: KEN 2022 40.0, GHA 2022 69.8.",
        Reply.tool("quant", input="Latest internet_users per market."),
        Reply.tool("data_files"),
        Reply.tool("run_python", code=QUANT),
        "GHA 2022 69.8; KEN 2022 40.0.",
        "Ghana leads on internet use (69.8% in 2022) against Kenya (40.0%).",
        Reply.tool("web_search", query="payment service provider licence Ghana Kenya 2025"),
        "GHA: Bank of Ghana PSP licence (https://example.org/a). KEN: CBK (https://example.org/a).",
        Reply.tool("web_search", query="mobile money market share Ghana Kenya"),
        "GHA: MTN MoMo leads. KEN: M-Pesa dominates (https://example.org/a).",
        "Ingia Ghana kwanza.",
    ]
    reviewer = ['{"verdict": "ready", "issues": []}']
    price = oq.catalog.Price(input=0.15, output=0.6)
    fakes = {"lead": FakeProvider(lead, prices=price), "worker": FakeProvider(worker, prices=price), "reviewer": FakeProvider(reviewer, prices=price)}
    llms = {role: oq.LLM("fake:m", providers={"fake": fake}, settings=oq.Settings()) for role, fake in fakes.items()}
    config = DeskConfig(home=tmp_path / "home", sandbox="subprocess", budget_usd=1.0, traces=tmp_path / "traces.db")
    return MarketEntryDesk(config, llms=llms, http=owid(), search=web_search, read_page=read_page), fakes


def test_the_team_researches_pauses_for_approval_and_publishes(tmp_path: Path) -> None:
    app, fakes = desk(tmp_path)
    business = "A Lagos payments startup (contact: founder@startup.example, +234 803 123 4567) wants to expand."

    paused = app.ask(business, ["Kenya", "GHA"], years=(2015, 2025), language="Swahili", run_id="m1")

    assert paused.status == "paused" and paused.draft is not None and paused.draft.markets[0].country == "GHA"
    [waiting] = paused.pending
    assert waiting.tool_name == "publish_memo"
    sent = json.dumps([m.model_dump(mode="json") for m in fakes["lead"].requests[0].messages])
    assert "founder@startup.example" not in sent and "803 123 4567" not in sent and "[email removed]" in sent
    assert (tmp_path / "home" / "runs" / "m1" / "data" / "internet_users.csv").is_file()

    done = app.decide("m1", {waiting.approval_id: True})

    assert done.status == "completed" and done.memo is not None and done.memo.local_summary == "Ingia Ghana kwanza."
    assert done.published == tmp_path / "home" / "published" / "m1.md"
    assert {(c.number.country, c.status) for c in done.checks} == {("GHA", "matches"), ("KEN", "differs")}  # 41.0 was not in the data
    published = (tmp_path / "home" / "published" / "m1.md").read_text(encoding="utf-8")
    assert "Enter Ghana first" in published and "| internet_users | 2022 | 69.80 | matches |" in published
    assert "https://ourworldindata.org/grapher/share-of-individuals-using-the-internet" in published  # the data actually used
    app.close()


def test_one_trace_shows_all_eight_agents_and_the_guardrail(tmp_path: Path) -> None:
    app, _ = desk(tmp_path)
    paused = app.ask("A Lagos payments startup. Call +234 803 123 4567.", ["KEN", "GHA"], language="Swahili", run_id="m2")
    app.tracer.flush()

    [first] = [t for t in app.traces.traces(run_id="m2") if t.status == "paused"]
    view = trace_view(app.traces, first.trace_id)
    agents = {span["name"] for span in view["spans"] if span["kind"] == "agent"}

    assert agents == {"lead", "macro_analyst", "data_scout", "quant", "regulation_researcher", "competition_researcher", "risk_reviewer", "localizer"}
    assert any(span["kind"] == "guardrail" and span["name"] == "input: redact_contacts" for span in view["spans"])
    assert any(span["kind"] == "approval" for span in view["spans"])
    assert first.project == "market-entry-desk" and first.model_calls == 20
    model = next(span for span in view["spans"] if span["kind"] == "model")
    assert model["input"] and model["tools_offered"]  # full content is kept for the trace UI
    assert paused.trace_ids
    app.close()


@pytest.mark.parametrize(
    ("text", "kept"),
    [("Call +234 803 123 4567 today", "Call [phone removed] today"), ("Mail a.b@c.co.ke", "Mail [email removed]"),
     ("Revenue grew 18% in 2024 to NGN 2,500,000", "Revenue grew 18% in 2024 to NGN 2,500,000")],
)
async def test_contacts_are_redacted_but_figures_are_not(text: str, kept: str) -> None:
    result = await RedactContacts().check(text, stage="input")
    assert (result.content or text) == kept


def test_an_invented_source_is_refused_before_anyone_is_asked() -> None:
    from market_entry.models import Source

    with pytest.raises(ValueError, match="web address"):
        Source(title="Internal analysis", url="internal_data_macro_analyst")

    assert Source(title="CBK", url="https://www.centralbank.go.ke/").url.startswith("https://")


def test_unknown_market_is_refused(tmp_path: Path) -> None:
    app, _ = desk(tmp_path)

    with pytest.raises(ValueError, match="Unknown African country"):
        app.ask("x", ["Atlantis"])

    app.close()


def test_a_guarded_run_lists_the_request_after_redaction(tmp_path: Path) -> None:
    app, _ = desk(tmp_path)
    app.ask("A Lagos payments startup. Call +234 803 123 4567.", ["KEN", "GHA"], run_id="m3")
    app.tracer.flush()

    [first] = [t for t in app.traces.traces(run_id="m3") if t.status == "paused"]
    assert first.input is not None and "[phone removed]" in first.input and "803 123 4567" not in first.input
    app.close()
