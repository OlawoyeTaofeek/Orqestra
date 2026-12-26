"""Bundles, more search backends, keys (argument, llm.yml, environment, per user), data, people and audio tools, offline.

Request and response shapes follow each service's API reference as read on 2026-12-18.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx2
import pytest

import orqestra as oq
from orqestra.core.settings import configure, reset_settings
from orqestra.errors import BudgetExceededError, ConfigurationError, ToolDefinitionError, ToolExecutionError
from orqestra.messages import ToolMessage
from orqestra.testing import FakeClock, FakeProvider, Reply
from orqestra.toolkit import SearchHit
from orqestra.toolkit.testing import offline, search
from orqestra.tools import ToolOutput, policy_of

KEYS = ("TAVILY_API_KEY", "EXA_API_KEY", "BRAVE_API_KEY", "FIRECRAWL_API_KEY", "SEARXNG_URL")


@pytest.fixture(autouse=True)
def no_keys(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in KEYS:
        monkeypatch.delenv(name, raising=False)

    reset_settings()
    configure(oq.Settings())
    yield
    reset_settings()


def fake_llm(*replies: Any) -> tuple[oq.LLM, FakeProvider]:
    fake = FakeProvider(replies)
    return oq.LLM("fake:m", settings=oq.Settings(), providers={"fake": fake}, clock=FakeClock()), fake


def call(tool: Any, context: Any = None, **arguments: Any) -> Any:
    return asyncio.run(tool.invoke(arguments, context))


def service(routes: dict[str, Any]) -> tuple[Callable[[httpx2.Request], httpx2.Response], list[httpx2.Request]]:
    """A stand-in for HTTP services: ``"METHOD host/path"`` to a JSON reply (or a function of the request)."""
    sent: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        reply = routes.get(f"{request.method} {request.url.host}{request.url.path}")

        if reply is None:
            return httpx2.Response(404, json={"error": "no route"})

        value = reply(request) if callable(reply) else reply
        return value if isinstance(value, httpx2.Response) else httpx2.Response(200, json=value)

    return handler, sent


def body(request: httpx2.Request) -> Any:
    return json.loads(request.content)


def bundle_tool(bundle: Any, name: str) -> Any:
    return next(tool for tool in bundle if tool.spec.name == name)


# ============================================================================
# KEYS
# ============================================================================


def test_a_key_comes_from_the_argument_then_llm_yml_then_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    handler, sent = service({"POST api.tavily.com/search": {"results": []}})
    monkeypatch.setenv("TAVILY_API_KEY", "from-env")
    monkeypatch.setenv("MY_TAVILY", "from-yml")

    with offline(handler):
        call(oq.toolkit.web_search(backend="tavily"), query="a")
        configure(oq.Settings(), toolkit={"tavily": {"api_key": "${MY_TAVILY}"}})
        call(oq.toolkit.web_search(backend="tavily"), query="b")
        call(oq.toolkit.web_search(backend="tavily", api_key="from-arg"), query="c")

    assert [r.headers["authorization"] for r in sent] == ["Bearer from-env", "Bearer from-yml", "Bearer from-arg"]


def test_llm_yml_sets_a_tools_options_and_code_overrides_them() -> None:
    configure(oq.Settings(), toolkit={"web_search": {"max_results": 3}})
    fake = search([SearchHit(title=str(n), url=f"https://example.org/{n}") for n in range(10)])

    with offline(service({})[0]):
        assert len(call(oq.toolkit.web_search(backend=fake), query="x").content) == 3
        assert len(call(oq.toolkit.web_search(backend=fake, max_results=6), query="x").content) == 6


def test_per_user_keys_come_from_each_runs_secrets_and_never_appear_in_the_tool() -> None:
    handler, sent = service({"POST api.tavily.com/search": {"results": [{"title": "T", "url": "https://t.example"}]}})
    tool = oq.toolkit.web_search(backend="tavily", api_key=oq.toolkit.PER_USER)
    keys = {"ada": "tvly-ada", "bola": "tvly-bola"}

    with offline(handler):
        for user in ("ada", "bola"):
            def secrets(name: str, user: str = user) -> str | None:
                return keys[user] if name == "TAVILY_API_KEY" else None

            call(tool, oq.RunContext(secrets=secrets), query="q")

        with pytest.raises(ConfigurationError, match=r"TAVILY_API_KEY is not set for this run"):
            call(tool, oq.RunContext(), query="q")

    assert [r.headers["authorization"] for r in sent] == ["Bearer tvly-ada", "Bearer tvly-bola"]
    assert "tvly" not in repr(tool)


def test_an_async_secrets_resolver_works_and_a_run_key_beats_the_configured_one() -> None:
    async def vault(name: str) -> str:
        return "tvly-customer"

    handler, sent = service({"POST api.tavily.com/search": {"results": []}})

    with offline(handler):
        call(oq.toolkit.web_search(backend="tavily", api_key="tvly-app"), oq.RunContext(secrets=vault), query="q")

    assert sent[0].headers["authorization"] == "Bearer tvly-customer"


def test_a_plaintext_key_in_llm_yml_is_refused(tmp_path: Path) -> None:
    (tmp_path / "llm.yml").write_text("toolkit:\n  exa:\n    api_key: sk-abcdefghijklmnop1234\n", encoding="utf-8")

    with pytest.raises(oq.errors.SecretInConfigError, match="toolkit.exa.api_key"):
        oq.load_settings(path=tmp_path / "llm.yml")


# ============================================================================
# SEARCH BACKENDS
# ============================================================================


def test_exa_search_sends_highlights_and_charges_what_exa_reports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXA_API_KEY", "exa-test")
    reply = {"results": [{"title": "Kenya fintech", "url": "https://k.example/a", "highlights": ["M-Pesa grew", "fees fell"], "publishedDate": "2026-11-01"}], "costDollars": {"total": 0.012}}
    handler, sent = service({"POST api.exa.ai/search": reply})

    with offline(handler):
        output = call(oq.toolkit.web_search(backend="exa", max_results=3), query="Kenya fintech")

    assert sent[0].headers["x-api-key"] == "exa-test"
    assert body(sent[0]) == {"query": "Kenya fintech", "numResults": 3, "type": "auto", "contents": {"highlights": {"maxCharacters": 600}}}
    assert output.content[0]["snippet"] == "M-Pesa grew ... fees fell" and output.cost_usd == 0.012


def test_brave_uses_its_header_and_strips_its_markup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAVE_API_KEY", "brave-test")
    reply = {"web": {"results": [{"title": "Lagos", "url": "https://l.example", "description": "<strong>Lagos</strong> traffic", "page_age": "2026-12-01"}]}}
    handler, sent = service({"GET api.search.brave.com/res/v1/web/search": reply})

    with offline(handler):
        output = call(oq.toolkit.web_search(backend="brave"), query="Lagos traffic")

    assert sent[0].headers["x-subscription-token"] == "brave-test" and sent[0].url.params["q"] == "Lagos traffic"
    assert output.content[0]["snippet"] == "Lagos traffic" and output.cost_usd == 0.005


def test_firecrawl_search_charges_the_credits_it_reports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
    reply = {"success": True, "data": {"web": [{"url": "https://f.example", "title": "F", "description": "d"}]}, "creditsUsed": 2}
    handler, sent = service({"POST api.firecrawl.dev/v2/search": reply})

    with offline(handler):
        output = call(oq.toolkit.web_search(backend="firecrawl"), query="q")

    assert sent[0].headers["authorization"] == "Bearer fc-test" and body(sent[0]) == {"query": "q", "limit": 5}
    assert output.cost_usd == pytest.approx(0.01)


def test_searxng_needs_its_address_and_explains_a_403(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ConfigurationError, match="SEARXNG_URL is not set"):
        oq.toolkit.web_search(backend="searxng")

    reply = {"results": [{"title": "Nairobi", "url": "https://n.example", "content": "c", "engine": "wikipedia"}]}
    handler, sent = service({"GET search.local/search": reply})

    with offline(handler):
        output = call(oq.toolkit.web_search(backend="searxng", base_url="http://search.local"), query="Nairobi")

    assert sent[0].url.params["format"] == "json" and output.content[0]["source"] == "searxng/wikipedia" and output.cost_usd is None

    with offline(lambda request: httpx2.Response(403)), pytest.raises(ToolExecutionError, match="add json to search: formats"):
        call(oq.toolkit.web_search(backend="searxng", base_url="http://search.local"), query="x")


def test_auto_picks_the_first_service_with_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAVE_API_KEY", "brave-test")
    handler, sent = service({"GET api.search.brave.com/res/v1/web/search": {"web": {"results": []}}})

    with offline(handler):
        call(oq.toolkit.web_search, query="q")

    assert sent[0].url.host == "api.search.brave.com"


def test_testing_search_returns_the_same_hits_for_every_query() -> None:
    fake = search([SearchHit(title="CBN circular", url="https://cbn.gov.ng/x", snippet="...")])

    with offline(service({})[0]):
        assert call(oq.toolkit.web_search(backend=fake), query="anything").content[0]["url"] == "https://cbn.gov.ng/x"

    assert fake.queries == ["anything"]


# ============================================================================
# BUNDLES
# ============================================================================


def test_bundles_name_their_tools_and_obey_only_approve_and_prefix() -> None:
    full = oq.toolkit.tavily(api_key="k")
    assert full.names() == ["tavily_search", "tavily_extract", "tavily_crawl", "tavily_map"]
    assert oq.toolkit.exa(api_key="k").names() == ["exa_search", "exa_contents", "exa_answer"]
    assert oq.toolkit.firecrawl(api_key="k").names() == ["firecrawl_scrape", "firecrawl_crawl", "firecrawl_map", "firecrawl_search", "firecrawl_extract"]

    picked = oq.toolkit.firecrawl(api_key="k", only=["scrape", "crawl"], approve=["crawl"], prefix=False)
    assert picked.names() == ["scrape", "crawl"]
    assert policy_of(bundle_tool(picked, "crawl")).needs_approval and not policy_of(bundle_tool(picked, "scrape")).needs_approval
    assert not any(policy_of(tool).side_effects for tool in full)

    with pytest.raises(ConfigurationError, match="unknown capability"):
        oq.toolkit.exa(api_key="k", only=["find_similar"])


def test_bundle_options_come_from_llm_yml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_FIRECRAWL", "fc-yml")
    configure(oq.Settings(), toolkit={"firecrawl": {"api_key": "${MY_FIRECRAWL}", "only": ["scrape", "map"], "approve": ["map"]}})

    bundle = oq.toolkit.firecrawl()

    assert bundle.names() == ["firecrawl_scrape", "firecrawl_map"] and policy_of(bundle_tool(bundle, "firecrawl_map")).needs_approval


def test_a_bundle_goes_straight_into_an_agent_and_clashes_fail_when_it_is_built() -> None:
    llm, _ = fake_llm("done")
    oq.Agent(llm, tools=[oq.toolkit.tavily(api_key="k"), oq.toolkit.exa(api_key="k"), oq.toolkit.web_search])

    with pytest.raises(ToolDefinitionError, match="two tools named 'search'"):
        oq.Agent(llm, tools=[oq.toolkit.tavily(api_key="k", prefix=False), oq.toolkit.exa(api_key="k", prefix=False)])


def test_tavily_extract_crawl_and_map_send_their_documented_shapes() -> None:
    handler, sent = service({
        "POST api.tavily.com/extract": {"results": [{"url": "https://a.example", "raw_content": "A" * 7000}], "failed_results": [{"url": "https://b.example", "error": "timeout"}], "usage": {"credits": 1}},
        "POST api.tavily.com/crawl": {"base_url": "https://docs.example", "results": [{"url": "https://docs.example/p", "raw_content": "page"}], "usage": {"credits": 3}},
        "POST api.tavily.com/map": {"base_url": "https://docs.example", "results": ["https://docs.example/a", "https://docs.example/b"], "usage": {"credits": 1}},
    })
    bundle = oq.toolkit.tavily(api_key="k")

    with offline(handler):
        extracted = call(bundle_tool(bundle, "tavily_extract"), urls=["https://a.example", "https://b.example"])
        crawled = call(bundle_tool(bundle, "tavily_crawl"), url="https://docs.example", instructions="pricing", limit=10)
        mapped = call(bundle_tool(bundle, "tavily_map"), url="https://docs.example")

    assert body(sent[0]) == {"urls": ["https://a.example", "https://b.example"], "extract_depth": "basic", "format": "markdown", "include_usage": True}
    assert extracted.content["failed"] == [{"url": "https://b.example", "error": "timeout"}]
    assert "1000 more characters not shown" in extracted.content["pages"][0]["content"] and extracted.untrusted
    assert body(sent[1])["instructions"] == "pricing" and body(sent[1])["limit"] == 10
    assert crawled.cost_usd == pytest.approx(0.024) and [c.url for c in crawled.sources] == ["https://docs.example/p"]
    assert mapped.content["urls"] == ["https://docs.example/a", "https://docs.example/b"] and mapped.cost_usd == pytest.approx(0.008)


def test_a_crawl_the_run_cannot_afford_is_refused_before_anything_is_sent() -> None:
    handler, sent = service({"POST api.tavily.com/crawl": {"results": []}})
    llm, _ = fake_llm(Reply.tool("tavily_crawl", url="https://docs.example", limit=50), "ok")
    agent = oq.Agent(llm, tools=[oq.toolkit.tavily(api_key="k", only=["crawl"])])
    budget = oq.Budget(max_cost_usd=0.05, unpriced="allow")  # 50 pages: 5 + 10 credits, $0.12

    with offline(handler), pytest.raises(BudgetExceededError, match="Tavily crawl was not sent"):
        agent.run("Read the docs", context=llm.new_context(budget=budget))

    assert sent == [] and budget.cost_usd == 0


def test_exa_contents_and_answer_report_sources_and_cost() -> None:
    handler, sent = service({
        "POST api.exa.ai/contents": {"results": [{"url": "https://a.example", "title": "A", "text": "body"}], "statuses": [{"id": "https://b.example", "status": "error", "error": {"tag": "CRAWL_NOT_FOUND"}}], "costDollars": {"total": 0.002}},
        "POST api.exa.ai/answer": {"answer": "About 25%.", "citations": [{"title": "Report", "url": "https://r.example"}], "costDollars": {"total": 0.005}},
    })
    bundle = oq.toolkit.exa(api_key="k")

    with offline(handler):
        read = call(bundle_tool(bundle, "exa_contents"), urls=["https://a.example", "https://b.example"])
        answered = call(bundle_tool(bundle, "exa_answer"), question="Kenya's mobile money share?")

    assert body(sent[0]) == {"urls": ["https://a.example", "https://b.example"], "text": {"maxCharacters": 6000}}
    assert read.content["failed"] == [{"url": "https://b.example", "error": "CRAWL_NOT_FOUND"}] and read.cost_usd == 0.002
    assert answered.content["answer"] == "About 25%." and [c.url for c in answered.sources] == ["https://r.example"]


def test_firecrawl_scrape_crawl_map_and_extract() -> None:
    polls = iter([{"status": "scraping", "data": []}, {"status": "completed", "creditsUsed": 2, "data": [{"markdown": "# Docs", "metadata": {"sourceURL": "https://d.example/a", "title": ["Docs"]}}]}])
    handler, sent = service({
        "POST api.firecrawl.dev/v2/scrape": lambda r: {"success": True, "data": {"json": {"price": 1200}}} if isinstance(body(r)["formats"][0], dict) else {"success": True, "data": {"markdown": "# Hi", "metadata": {"title": "Hi", "sourceURL": "https://s.example"}}},
        "POST api.firecrawl.dev/v2/crawl": {"success": True, "id": "job-1", "url": "https://api.firecrawl.dev/v2/crawl/job-1"},
        "GET api.firecrawl.dev/v2/crawl/job-1": lambda r: next(polls),
        "POST api.firecrawl.dev/v2/map": {"success": True, "links": [{"url": "https://d.example/a", "title": "A"}, {"url": "https://d.example/b"}]},
    })
    bundle = oq.toolkit.firecrawl(api_key="k", poll_every=0.0)

    with offline(handler):
        scraped = call(bundle_tool(bundle, "firecrawl_scrape"), url="https://s.example")
        crawled = call(bundle_tool(bundle, "firecrawl_crawl"), url="https://d.example", limit=5)
        mapped = call(bundle_tool(bundle, "firecrawl_map"), url="https://d.example")
        extracted = call(bundle_tool(bundle, "firecrawl_extract"), urls=["https://shop.example"], prompt="the price", fields={"price": "number"})

    assert scraped.content["title"] == "Hi" and body(sent[0])["formats"] == ["markdown"]
    assert crawled.content["pages"][0]["title"] == "Docs" and crawled.cost_usd == pytest.approx(0.01)
    assert mapped.content["urls"] == ["https://d.example/a", "https://d.example/b"]
    assert extracted.content["results"] == [{"url": "https://shop.example", "data": {"price": 1200}}]
    assert body(sent[-1])["formats"] == [{"type": "json", "prompt": "the price", "schema": {"type": "object", "properties": {"price": {"type": "number"}}}}]


def test_a_refused_bundle_key_becomes_an_error_the_model_can_read() -> None:
    handler, _ = service({"POST api.exa.ai/answer": lambda r: httpx2.Response(401, json={"error": "bad key"})})

    with offline(handler), pytest.raises(ToolExecutionError, match="Exa refused the key .* Check EXA_API_KEY"):
        call(bundle_tool(oq.toolkit.exa(api_key="k"), "exa_answer"), question="q")


def test_bundles_refuse_addresses_that_are_not_web_pages() -> None:
    with offline(service({})[0]), pytest.raises(ToolExecutionError, match="not a web address"):
        call(bundle_tool(oq.toolkit.firecrawl(api_key="k"), "firecrawl_scrape"), url="file:///etc/passwd")


# ============================================================================
# read_page OPTIONS
# ============================================================================


def test_read_page_can_read_through_firecrawl_or_tavily() -> None:
    handler, sent = service({
        "POST api.firecrawl.dev/v2/scrape": {"success": True, "data": {"markdown": "Rendered by JS", "metadata": {"title": "App", "url": "https://app.example/final"}}},
        "POST api.tavily.com/extract": {"results": [{"url": "https://t.example", "raw_content": "Tavily text"}], "usage": {"credits": 1}},
    })

    with offline(handler):
        firecrawled = call(oq.toolkit.read_page(backend="firecrawl", api_key="fc"), url="https://app.example")
        tavilied = call(oq.toolkit.read_page(backend="tavily", api_key="tv"), url="https://t.example")

    assert firecrawled.content["url"] == "https://app.example/final" and "Rendered by JS" in firecrawled.content["content"] and firecrawled.cost_usd == 0.005
    assert tavilied.content["content"].startswith("Tavily text") and tavilied.cost_usd == 0.008
    assert sent[0].headers["authorization"] == "Bearer fc" and sent[1].headers["authorization"] == "Bearer tv"


def test_read_page_with_allow_pdf_false_refuses_pdfs() -> None:
    def site(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/robots.txt":
            return httpx2.Response(404)

        return httpx2.Response(200, content=b"%PDF-1.7 ...", headers={"content-type": "application/pdf"})

    with offline(site), pytest.raises(ToolExecutionError, match="does not read PDFs"):
        call(oq.toolkit.read_page(allow_pdf=False), url="https://example.org/report.pdf")


def test_read_page_settings_are_checked() -> None:
    with pytest.raises(ConfigurationError, match="Unknown read_page backend"):
        oq.toolkit.read_page(backend="jina")

    with pytest.raises(ConfigurationError, match="FIRECRAWL_API_KEY is not set"):
        oq.toolkit.read_page(backend="firecrawl")


# ============================================================================
# DATA, PEOPLE, AUDIO
# ============================================================================


@pytest.fixture
def shop(tmp_path: Path) -> Path:
    (tmp_path / "sales.csv").write_text(
        'date,city,item,amount\n2026-12-01,Lagos,Rice,"12,500"\n2026-12-01,Abuja,Beans,3000\n2026-12-02,Lagos,Beans,₦4000\n2026-12-03,Kano,Rice,7000\n',
        encoding="utf-8",
    )
    (tmp_path / "orders.json").write_text(
        json.dumps({"orders": [{"id": 1, "status": "paid", "total": 7000, "customer": {"name": "Ada"}}, {"id": 2, "status": "open", "total": 2500, "customer": {"name": "Bola"}}]}),
        encoding="utf-8",
    )
    return tmp_path


def test_csv_query_filters_groups_and_adds_up(shop: Path) -> None:
    tool = oq.toolkit.csv_query(folder=shop)

    overview = json.loads(call(tool, path="sales.csv"))
    grouped = json.loads(call(tool, path="sales.csv", group_by="city", aggregate=["sum:amount", "count"], order_by="-sum_amount"))
    filtered = json.loads(call(tool, path="sales.csv", where=["item = rice", "amount > 8000"], columns=["city", "amount"]))

    assert overview["columns"] == ["date", "city", "item", "amount"] and overview["rows"] == 4
    assert grouped["rows"][0] == {"city": "Lagos", "sum_amount": 16500, "count": 2}
    assert filtered["rows"] == [{"city": "Lagos", "amount": "12,500"}]

    with pytest.raises(ToolExecutionError, match="No column 'price'. Columns: date, city, item, amount"):
        call(tool, path="sales.csv", where=["price > 1"])


def test_json_query_answers_path_expressions(shop: Path) -> None:
    tool = oq.toolkit.json_query(folder=shop)

    assert json.loads(call(tool, path="orders.json", query="orders[?status == 'paid'].customer.name")) == {"count": 1, "values": ["Ada"]}
    assert json.loads(call(tool, path="orders.json", query="orders[-1].total")) == 2500
    assert json.loads(call(tool, path="orders.json"))["fields"] == {"orders": "list"}
    assert oq.toolkit.query_json({"a": [{"n": 1}, {"n": 9}]}, "a[?n >= 5].n") == [9]

    for bad, message in (({"path": "../orders.json"}, "outside the folder"), ({"path": "orders.json", "query": "orders[?x"}, "Cannot read the query")):
        with pytest.raises(ToolExecutionError, match=message):
            call(tool, **bad)


def test_ask_user_uses_your_channel_and_says_when_no_one_can_be_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[tuple[str, list[str]]] = []

    async def whatsapp(question: str, options: list[str]) -> str:
        asked.append((question, list(options)))
        return "Ikeja"

    llm, fake = fake_llm(Reply.tool("ask_user", question="Which branch?", options=["Ikeja", "Lekki"]), "Ikeja it is.")
    result = oq.Agent(llm, tools=[oq.toolkit.ask_user(ask=whatsapp)]).run("Book a pickup")

    assert asked == [("Which branch?", ["Ikeja", "Lekki"])] and result.text == "Ikeja it is."
    assert fake.requests[1].messages[-1].text == "Ikeja"

    monkeypatch.setattr("sys.stdin", None)

    with pytest.raises(ToolExecutionError, match="No one can be asked right now"):
        call(oq.toolkit.ask_user, question="Anyone there?")


def test_transcribe_reads_audio_in_its_folder_through_a_media_provider(tmp_path: Path) -> None:
    from orqestra.core.media import TranscriptionRequest, TranscriptionResponse
    from orqestra.llm.media import register_media_provider, unregister_media_provider

    heard: list[bytes] = []

    class Ears:
        name = "ears"

        async def transcribe(self, request: TranscriptionRequest) -> TranscriptionResponse:
            assert isinstance(request.audio, bytes)
            heard.append(request.audio)
            return TranscriptionResponse(text=" Deliver to Yaba tomorrow. ", model=request.model or "", provider="ears")

    (tmp_path / "note.ogg").write_bytes(b"OggS-fake-audio")
    (tmp_path / "notes.txt").write_text("not audio", encoding="utf-8")
    register_media_provider("ears", Ears, replace=True)

    try:
        tool = oq.toolkit.transcribe(model="ears:small", folder=tmp_path)

        assert call(tool, audio="note.ogg") == "Deliver to Yaba tomorrow." and heard == [b"OggS-fake-audio"]

        with pytest.raises(ToolExecutionError, match="not an audio file"):
            call(tool, audio="notes.txt")
    finally:
        unregister_media_provider("ears")


def test_toolkit_tools_can_be_called_directly() -> None:
    assert asyncio.run(oq.toolkit.calculator.invoke({"expression": "2 + 2"})) == 4
    assert oq.toolkit.current_time(timezone="UTC").invoke_sync({})  # a ready-made, configured tool
    assert isinstance(asyncio.run(oq.toolkit.web_search(backend=search([])).ainvoke({"query": "x"})), ToolOutput)


def test_a_tool_result_message_is_what_the_model_sees() -> None:
    llm, fake = fake_llm(Reply.tool("csv_query", path="missing.csv"), "Sorry.")

    oq.Agent(llm, tools=[oq.toolkit.csv_query(folder=".")]).run("Totals?")

    returned = fake.requests[1].messages[-1]
    assert isinstance(returned, ToolMessage) and returned.is_error and "does not exist" in returned.text


def test_the_result_tells_where_each_call_went_and_which_trace_it_belongs_to() -> None:
    llm, _ = fake_llm(Reply.tool("calculator", expression="2*21"), "42")
    context = llm.new_context()

    result = oq.Agent(llm, tools=[oq.toolkit.calculator]).run("2*21?", context=context)

    assert result.trace_id == context.trace_id
    assert len(result.attempts) == 2 and all(attempt.model for attempt in result.attempts)
    assert isinstance(result.routing, list) and result.reasoning == ""


def test_finish_gives_a_typed_output_even_without_output_type() -> None:
    from pydantic import BaseModel

    class Plan(BaseModel):
        steps: list[str]
        estimated_cost_ngn: int

    llm, _ = fake_llm(Reply.tool("finish", answer={"steps": ["buy rice"], "estimated_cost_ngn": 45000}))
    result = oq.Agent(llm, tools=[oq.toolkit.finish(output_type=Plan)]).run("Plan the restock")

    output: object = result.output
    assert output == Plan(steps=["buy rice"], estimated_cost_ngn=45000) and result.stop_reason == "tool"


def test_toolkit_tools_work_in_a_plain_executor_and_charge_the_runs_budget() -> None:
    from orqestra.core.messages import ToolCall

    fake = search([SearchHit(title="CBN circular", url="https://cbn.gov.ng/c")], cost_per_search=0.008)
    executor = oq.tools.ToolExecutor([oq.toolkit.web_search(backend=fake), oq.toolkit.read_page])
    budget = oq.Budget(max_cost_usd=0.05, unpriced="allow")
    context = oq.RunContext(budget=budget)

    with offline(service({})[0]):
        done = asyncio.run(executor.execute_many([ToolCall.from_arguments("web_search", {"query": "POS charges"}, id="c1")], context))

    assert not done[0].is_error and done[0].result.metadata["sources"] == [{"url": "https://cbn.gov.ng/c", "title": "CBN circular"}]
    assert budget.cost_usd == pytest.approx(0.008)
