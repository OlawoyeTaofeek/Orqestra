"""The examples run as written. The model is scripted, so this is free and needs no key."""

from __future__ import annotations

import importlib.util
import io
import json
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx2
import pytest
from rich.console import Console

import orqestra as oq
from orqestra.testing import FakeProvider, Reply

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))
ORDER = (
    '{"customer": "Chidi", "items": [{"name": "rice", "quantity": 2, "unit_price_ngn": 85000}, '
    '{"name": "indomie", "quantity": 3, "unit_price_ngn": 12500}], "delivery_area": "Yaba", "mood": "happy"}'
)
REFUND = [
    Reply.tool("lookup_order", order_id="ORD-1001"),
    Reply.tool("refund", order_id="ORD-1001", amount_ngn=25000),
    "All done.",
]
PAYOUT = Reply.tool("pay_supplier", invoice="INV-77", account="0123456789", amount_ngn=150_000)
SCRIPTS: dict[str, tuple[list[Any], str]] = {
    "01_basic_chat": (["An API lets programs talk.", "Nice to meet you!", "You sell shoes."], "You sell shoes."),
    "02_streaming": (["Prices fall after harvest."], "Prices fall after harvest."),
    "03_typed_output": ([ORDER], "Chidi, Yaba: NGN 207,500"),
    "04_tools_with_approval": (REFUND, "NGN 25,000 refunded for ORD-1001"),
    "05_routing_and_budget": (["Jollof", "Ugali", "Waakye"], "Stopped: Budget"),
    "06_payments_never_twice": ([PAYOUT, "Paid.", PAYOUT, "Already paid."], "Transfers at the bank: 1\nPayments given back instead of sent again: 1"),
    "07_agent_team": (
        [Reply.tool("transfer_to_billing", reason="payment question"), Reply.tool("find_order", order_id="ORD-1001"), "You paid NGN 25,000.", "You are Amaka."],
        "Path: front_desk -> billing\nAnswer: You paid NGN 25,000.\nAnswer: You are Amaka.",
    ),
    "08_mcp_tools": ([Reply.tool("stock", item="rice"), "Yes: 40 bags of rice."], "Tools from the MCP server: stock\nAnswer: Yes: 40 bags of rice."),
    "11_knowledge_base": (
        [Reply.tool("search_policies", query="damaged item replacement"), "It is replaced free of charge [1]."],
        "Indexed 3 documents as 4 chunks; adding again changed 0.\n  1. policies/refunds.md (Refunds > Damaged items)",
    ),
}


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"example_{name}", ROOT / "examples" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def scripted(replies: list[Any]) -> oq.LLM:
    fake = FakeProvider(replies, prices=oq.catalog.Price(input=0.15, output=0.6))  # priced, so budgets can be kept
    return oq.LLM("fake:m", providers={"fake": fake}, settings=oq.Settings())


def test_every_example_has_a_script_here() -> None:
    assert [path.stem for path in EXAMPLES] == sorted([*SCRIPTS, "09_travel_agent", "10_research_desk"])


def travel_services(request: httpx2.Request) -> httpx2.Response:
    """Answers like Open-Meteo and Wikipedia do (shapes taken from the real services)."""
    if request.url.host == "geocoding-api.open-meteo.com":
        place = {"name": "Mombasa", "latitude": -4.05466, "longitude": 39.66359, "country": "Kenya", "admin1": "Mombasa County", "timezone": "Africa/Nairobi", "population": 1208333}
        return httpx2.Response(200, json={"results": [place]})

    if request.url.host == "api.open-meteo.com":
        daily = {
            "time": ["2026-12-18", "2026-12-19", "2026-12-20"],
            "weather_code": [80, 80, 53],
            "temperature_2m_max": [30.8, 31.0, 31.6],
            "temperature_2m_min": [25.1, 24.5, 25.9],
            "precipitation_probability_max": [100, 98, 94],
            "precipitation_sum": [6.2, 4.1, 1.4],
            "uv_index_max": [9.0, 9.4, 10.1],
        }
        return httpx2.Response(200, json={"timezone": "Africa/Nairobi", "utc_offset_seconds": 10800, "daily": daily})

    if request.url.host == "en.wikipedia.org":
        return httpx2.Response(200, json={"title": "Mombasa", "description": "City in Kenya", "extract": "Mombasa is a coastal city in southeastern Kenya."})

    return httpx2.Response(404)


def test_the_travel_agent_runs_with_its_services_stood_in(capsys: pytest.CaptureFixture[str]) -> None:
    card = {
        "place": "Mombasa",
        "country": "Kenya",
        "local_time": "Friday 18 December 2026, 13:46",
        "days": [{"date": "2026-12-20", "weather": "drizzle", "high_c": 31.6, "low_c": 25.9, "rain_chance_pct": 94, "tip": "Sunscreen."}],
        "pack": ["umbrella"],
        "worth_knowing": "A coastal city. Fort Jesus is worth a visit.",
    }
    replies = [
        Reply.tool("find_place", name="Mombasa"),
        Reply.tool("forecast", latitude=-4.05, longitude=39.66, days=3),
        Reply.tool("guide", input="Tell me about Mombasa, Kenya."),
        Reply.tool("wikipedia_summary", title="Mombasa"),  # the guide, inside the planner's run
        "A coastal city. Fort Jesus is worth a visit.",
        json.dumps(card),
        "The 20th: the least rain.",
    ]
    fake = FakeProvider(replies, prices=oq.catalog.Price(input=0.15, output=0.6))
    load("09_travel_agent").main(oq.LLM("fake:m", providers={"fake": fake}, settings=oq.Settings()), transport=httpx2.MockTransport(travel_services))
    out = capsys.readouterr().out

    assert "Mombasa, Kenya" in out and "Tools used: find_place, forecast, guide" in out and "Follow-up: The 20th" in out
    forecast_result = fake.requests[2].messages[-1].text
    assert '"weather": "light rain showers"' in forecast_result and '"local_time_now"' in forecast_result
    assert "southeastern Kenya" in fake.requests[4].messages[-1].text  # the guide read the Wikipedia summary


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_the_example_runs(name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    replies, expected = SCRIPTS[name]
    monkeypatch.setattr("builtins.input", lambda _question: "y")
    load(name).main(scripted(replies))

    assert expected in capsys.readouterr().out


def test_a_refused_refund_does_not_happen(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("builtins.input", lambda _question: "n")
    load("04_tools_with_approval").main(scripted(REFUND))

    assert "refunded" not in capsys.readouterr().out


@pytest.mark.parametrize("page", ["README.md", "docs/quickstart.md"])
def test_the_code_in_the_docs_uses_names_that_exist(page: str) -> None:
    """Every ``oq.<name>`` in a Python block must be public today (a moved name would raise).

    A block whose first line is ``# PLANNED`` shows a designed API that is not built yet: it must still be valid
    Python, but its names are allowed not to exist.
    """
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / page).read_text(encoding="utf-8"), re.DOTALL)
    assert blocks

    for block in blocks:
        compile(block, page, "exec")

        if block.startswith("# PLANNED"):
            continue

        for dotted in re.findall(r"\boq\.([\w.]+)", block):
            value: Any = oq

            for part in dotted.rstrip(".").split("."):
                value = getattr(value, part)


def test_the_research_desk_runs_three_agents_and_writes_a_cited_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from orqestra.toolkit import SearchHit
    from orqestra.toolkit.testing import search

    brief = {
        "title": "Mobile money in 2026",
        "answer": "Use grew; research finds households smooth shocks better.",
        "key_points": [
            {"point": "M-Pesa passed 60 million users.", "source": "https://news.example/mpesa"},
            {"point": "Fees fell in Ghana.", "source": "https://news.example/ghana"},
            {"point": "Households saved more.", "source": "https://arxiv.org/abs/2612.00001"},
        ],
        "open_questions": ["Effects on rural women"],
        "report_file": "report.md",
    }
    replies = [
        Reply.tool("current_time"),
        Reply.tool("web_researcher", input="Mobile money changes in Africa in 2026"),
        Reply.tool("web_search", query="mobile money Africa 2026"),  # the researcher, inside the editor's run
        "M-Pesa passed 60 million users (https://news.example/mpesa).",
        Reply.tool("paper_scout", input="mobile money household welfare"),
        "One 2026 paper finds households saved more (https://arxiv.org/abs/2612.00001).",  # the scout
        Reply.tool("write_file", path="report.md", content="# Mobile money in 2026\n"),
        Reply.tool("finish", answer=brief),
    ]
    fake = FakeProvider(replies, prices=oq.catalog.Price(input=0.15, output=0.6))
    found = search([SearchHit(title="M-Pesa users", url="https://news.example/mpesa", snippet="60 million")])
    llm = oq.LLM("fake:m", providers={"fake": fake}, settings=oq.Settings())

    screen = io.StringIO()
    console = Console(file=screen, width=200, color_system=None, force_terminal=False)

    result = load("10_research_desk").main(llm, out_dir=tmp_path, search=oq.toolkit.web_search(backend=found), live=True, console=console)
    out = screen.getvalue()

    assert result.title == "Mobile money in 2026" and len(result.key_points) == 3  # a typed Brief, from finish
    assert (tmp_path / "report.md").read_text(encoding="utf-8").startswith("# Mobile money")
    assert "Tools used: current_time, web_researcher, paper_scout, write_file, finish" in out
    assert "Sources gathered: 1; key points backed by them: 1 of 3" in out and "(written)" in out
    ghana = next(line for line in out.splitlines() if "https://news.example/ghana" in line)
    assert "✗ not returned by any tool" in ghana
    assert found.queries == ["mobile money Africa 2026"]
    # the live view: each agent, the hand-offs, the tools with their arguments and output, and the cost table
    assert "▶ web_researcher starts, asked by editor" in out and "▶ paper_scout starts, asked by editor" in out
    assert '⚙ web_search {"query": "mobile money Africa 2026"}' in out and "https://news.example/mpesa" in out
    assert "↩ web_researcher hands its answer back to editor" in out and "run completed" in out
    assert capsys.readouterr().out == ""  # everything went to the console it was given
