"""Service bundles: everything one search-and-read service offers, as separate tools sharing one key.

    tools=[oq.toolkit.tavily()]                          # tavily_search, tavily_extract, tavily_crawl, tavily_map
    tools=[oq.toolkit.exa()]                             # exa_search, exa_contents, exa_answer
    tools=[oq.toolkit.firecrawl()]                       # firecrawl_scrape, firecrawl_crawl, firecrawl_map, firecrawl_search, firecrawl_extract
    oq.toolkit.tavily(only=["search", "extract"])        # pick capabilities
    oq.toolkit.firecrawl(approve=["crawl"])              # a person approves each crawl (and sees its real arguments)
    oq.toolkit.exa(prefix=False)                         # plain names: search, contents, answer

Options not given in code come from ``llm.yml`` (``toolkit: tavily: {api_key: ${TAVILY_API_KEY}, only: [search]}``), then
the environment (``TAVILY_API_KEY``, ``EXA_API_KEY``, ``FIRECRAWL_API_KEY``). A bundle is a ``Toolbox``, so it goes
straight into ``tools=[...]`` next to other tools; a name clash fails when the agent is built.

Every call is paid: the price is reserved on the run's budget before the request is sent (a run that cannot afford it
stops before spending), and what the service reports it charged is what is recorded. Everything fetched is shown to
the model as untrusted content, and its addresses become the run's citations.

API shapes and prices were checked against each service's documentation on 2026-12-18:
https://docs.tavily.com/documentation/api-credits, https://exa.ai/pricing, https://www.firecrawl.dev/pricing and the
three API references. Two capabilities differ from older plans for these bundles: Exa marks ``findSimilar`` deprecated
("prefer /search with a query describing the source"), so there is no ``exa_find_similar``; Firecrawl removed its
``/extract`` endpoint on 2026-12-17, so ``firecrawl_extract`` uses its replacement, a scrape with a JSON format.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import httpx2

from orqestra.core.blocks import Citation
from orqestra.core.errors import ConfigurationError
from orqestra.core.protocols import ToolContext
from orqestra.toolkit._net import FetchError, new_client
from orqestra.toolkit._tool import Key, configured, find_key
from orqestra.toolkit.search import SearchError, _exa_cost, exa_estimate, firecrawl_search
from orqestra.tools.decorator import FunctionTool, tool
from orqestra.tools.output import ToolOutput, paid
from orqestra.tools.registry import Toolbox

__all__ = ["ServiceError", "ToolBundle", "exa", "firecrawl", "tavily"]

_PAGE_CHARS = 6_000  # per page in crawl and multi-page results
_MAX_CHARS = 30_000  # per tool result


class ServiceError(SearchError):
    """A service refused or failed a call. The message is written for the model to read."""


def _ceil(amount: float, per: float) -> int:
    return int(-(-amount // per))


class ToolBundle(Toolbox):
    """The tools of one service. A ``Toolbox``: put it in ``tools=[...]`` as it is, or unpack it."""

    def __init__(
        self,
        provider: str,
        made: Mapping[str, FunctionTool[..., Any]],
        *,
        only: Iterable[str] | None,
        approve: Iterable[str] | None,
        prefix: bool,
    ) -> None:
        chosen = list(only) if only is not None else list(made)

        for label, names in (("only", chosen), ("approve", list(approve or ()))):
            unknown = [name for name in names if name not in made]

            if unknown:
                raise ConfigurationError(f"{provider}({label}=...): unknown capability {unknown}. Choose from {sorted(made)}.")

        if not chosen:
            raise ConfigurationError(f"{provider}(only=[]) leaves no tools.")

        needs_ok = set(approve or ())
        tools = []

        for capability in chosen:
            made_tool = made[capability]
            name = f"{provider}_{capability}" if prefix else capability
            changes: dict[str, Any] = {"name": name} if name != made_tool.name else {}

            if capability in needs_ok:
                changes["needs_approval"] = True

            tools.append(_renamed(made_tool, **changes) if changes else made_tool)

        self.provider = provider
        self.capabilities = tuple(chosen)
        super().__init__(*tools)

    def __repr__(self) -> str:
        return f"oq.toolkit.{self.provider}({', '.join(self.names())})"


def _renamed(made: FunctionTool[..., Any], *, name: str | None = None, needs_approval: bool | None = None) -> FunctionTool[..., Any]:
    copy = made.with_policy(needs_approval=needs_approval) if needs_approval is not None else made

    if name is not None:
        return tool(copy.fn, name=name, **_policy_kwargs(copy))

    return copy


def _policy_kwargs(made: FunctionTool[..., Any]) -> dict[str, Any]:
    policy = made.policy

    return {
        "timeout": policy.timeout,
        "retries": policy.retries,
        "max_result_chars": policy.max_result_chars,
        "needs_approval": policy.needs_approval,
        "side_effects": policy.side_effects,
        "tags": policy.tags,
    }


def _settings(provider: str, **given: Any) -> dict[str, Any]:
    """Code options, filled in from ``llm.yml``'s ``toolkit: <provider>:``."""
    entry = configured(provider)
    from_file = entry.given() if entry is not None else {}

    return {key: value if value is not None else from_file.get(key) for key, value in given.items()}


async def _call(service: str, variable: str, method: str, url: str, *, headers: dict[str, str], body: Any = None) -> Any:
    try:
        async with new_client(timeout=180.0) as http:
            response = await http.request(method, url, json=body, headers=headers)
    except httpx2.HTTPError as exc:
        raise ServiceError(f"{service} could not be reached ({type(exc).__name__}).") from exc

    code = response.status_code

    if code in (401, 403) and "url" not in response.text[:300].lower():
        raise ServiceError(f"{service} refused the key (HTTP {code}). Check {variable}.")

    if code in (402, 432, 433):
        raise ServiceError(f"{service}: the plan's credits or limit are used up (HTTP {code}).")

    if code == 429:
        raise ServiceError(f"{service} is rate limiting (HTTP 429). Wait a little and try again.")

    if code >= 400:
        raise ServiceError(f"{service} refused the request (HTTP {code}): {_reason(response)}")

    return response.json()


def _reason(response: httpx2.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text[:200]

    if isinstance(data, Mapping):
        detail = data.get("error") or data.get("detail") or data.get("message") or data
        return str(detail.get("error", detail) if isinstance(detail, Mapping) else detail)[:300]

    return str(data)[:300]


def _public(url: str) -> str:
    """Only http(s) addresses go to a service (it fetches them from its own servers)."""
    if not url.lower().startswith(("http://", "https://")):
        raise FetchError(f"{url!r} is not a web address: give one starting with https://.")

    return url


def _pages(items: Sequence[Mapping[str, Any]], *, text: str = "raw_content", title: str = "title") -> list[dict[str, Any]]:
    out = []

    for item in items:
        body = str(item.get(text) or "")
        cut = f"\n[{len(body) - _PAGE_CHARS} more characters not shown]" if len(body) > _PAGE_CHARS else ""
        out.append({"url": item.get("url", ""), "title": item.get(title) or "", "content": body[:_PAGE_CHARS] + cut})

    return out


def _sourced(content: Any, urls: Iterable[tuple[str, str | None]], cost: float | None) -> ToolOutput:
    seen: dict[str, str | None] = {}

    for url, title in urls:
        if url and url not in seen:
            seen[url] = title or None

    return ToolOutput(content, sources=[Citation(title=t, url=u) for u, t in seen.items()], untrusted=True, cost_usd=cost)


# ============================================================================
# TAVILY
# ============================================================================


def tavily(
    *,
    api_key: Any = None,
    only: Iterable[str] | None = None,
    approve: Iterable[str] | None = None,
    prefix: bool | None = None,
    cost_per_credit: float | None = None,
) -> ToolBundle:
    """Tavily: ``search``, ``extract`` (read up to 20 pages), ``crawl`` (read a site) and ``map`` (list a site's pages).

    Credits (2026-12-18): a basic search is 1; extract is 1 per 5 pages read; map is 1 per 10 pages found (2 with
    ``instructions``); crawl is map plus extract. Pay-as-you-go credits cost $0.008 (``cost_per_credit=`` for your plan).
    """
    o = _settings("tavily", only=only, approve=approve, prefix=prefix, cost_per_credit=cost_per_credit)
    key = find_key(api_key, "TAVILY_API_KEY", what="oq.toolkit.tavily()", sections=("tavily",))
    price = o["cost_per_credit"] if o["cost_per_credit"] is not None else 0.008
    endpoint = "https://api.tavily.com"

    async def run(ctx: ToolContext, path: str, body: dict[str, Any], credits: float, label: str) -> tuple[Any, float]:
        secret = await key.get(ctx)

        async with paid(ctx, credits * price, label=label) as charge:
            data = await _call("Tavily", key.variable, "POST", f"{endpoint}/{path}", headers={"Authorization": f"Bearer {secret}"}, body={**body, "include_usage": True})
            used = (data.get("usage") or {}).get("credits")

            if isinstance(used, (int, float)) and used > 0:
                charge.cost_usd = used * price

        return data, charge.cost_usd

    async def search(
        query: str,
        ctx: ToolContext,
        max_results: int = 5,
        topic: str = "general",
        time_range: str | None = None,
        include_domains: list[str] | None = None,
    ) -> ToolOutput:
        """Search the web with Tavily. Returns pages with their address and the passage that matches.

        Args:
            query: What to look for, in plain words.
            max_results: How many results (1 to 20).
            topic: "general", "news" (recent, dated results) or "finance".
            time_range: Only results from the last "day", "week", "month" or "year".
            include_domains: Only these sites, e.g. ["cbn.gov.ng"].
        """
        body: dict[str, Any] = {"query": query, "max_results": max(1, min(max_results, 20)), "search_depth": "basic", "topic": topic, "auto_parameters": False}
        body.update({k: v for k, v in (("time_range", time_range), ("include_domains", include_domains)) if v})
        data, cost = await run(ctx, "search", body, 1, "Tavily search")
        hits = [
            {"title": r.get("title", ""), "url": r["url"], "snippet": (r.get("content") or "")[:1000], **({"published": r["published_date"]} if r.get("published_date") else {})}
            for r in data.get("results", [])
            if r.get("url")
        ]

        return _sourced(hits or f"No results for {query!r}.", ((h["url"], h["title"]) for h in hits), cost)

    async def extract(urls: list[str], ctx: ToolContext, query: str | None = None) -> ToolOutput:
        """Read up to 20 web pages at once and return their text as Markdown.

        Args:
            urls: The page addresses (at most 20).
            query: Optional: what you are looking for, so the most relevant parts of each page come first.
        """
        chosen = [_public(u) for u in urls][:20]

        if not chosen:
            raise ServiceError("Give at least one address.")

        body: dict[str, Any] = {"urls": chosen, "extract_depth": "basic", "format": "markdown", **({"query": query} if query else {})}
        data, cost = await run(ctx, "extract", body, _ceil(len(chosen), 5), "Tavily extract")
        pages = _pages(data.get("results", []))
        failed = [{"url": f.get("url"), "error": f.get("error")} for f in data.get("failed_results", [])]

        return _sourced({"pages": pages, **({"failed": failed} if failed else {})}, ((p["url"], None) for p in pages), cost)

    async def crawl(url: str, ctx: ToolContext, instructions: str | None = None, limit: int = 10, max_depth: int = 1) -> ToolOutput:
        """Read many pages of one website, starting from an address and following its links.

        Args:
            url: Where to start, e.g. "https://docs.example.com".
            instructions: Optional: which pages matter, in plain words ("only pricing pages").
            limit: Most pages to read (1 to 50).
            max_depth: How many links deep to follow (1 to 3).
        """
        pages_wanted = max(1, min(limit, 50))
        body: dict[str, Any] = {"url": _public(url), "limit": pages_wanted, "max_depth": max(1, min(max_depth, 3)), "extract_depth": "basic", "format": "markdown"}
        mapping = _ceil(pages_wanted, 10) * (2 if instructions else 1)

        if instructions:
            body["instructions"] = instructions

        data, cost = await run(ctx, "crawl", body, mapping + _ceil(pages_wanted, 5), "Tavily crawl")
        pages = _pages(data.get("results", []))

        return _sourced({"base_url": data.get("base_url", url), "pages": pages}, ((p["url"], None) for p in pages), cost)

    async def map_site(url: str, ctx: ToolContext, instructions: str | None = None, limit: int = 50, max_depth: int = 1) -> ToolOutput:
        """List the page addresses of a website (no page text), to choose what to read.

        Args:
            url: The site, e.g. "https://docs.example.com".
            instructions: Optional: which pages matter, in plain words.
            limit: Most addresses to return (1 to 200).
            max_depth: How many links deep to follow (1 to 3).
        """
        wanted = max(1, min(limit, 200))
        body: dict[str, Any] = {"url": _public(url), "limit": wanted, "max_depth": max(1, min(max_depth, 3)), **({"instructions": instructions} if instructions else {})}
        data, cost = await run(ctx, "map", body, _ceil(wanted, 10) * (2 if instructions else 1), "Tavily map")
        links = [link for link in data.get("results", []) if isinstance(link, str)]

        return _sourced({"base_url": data.get("base_url", url), "urls": links}, (), cost)

    made: dict[str, FunctionTool[..., Any]] = {
        "search": tool(search, name="tavily_search", timeout=30.0, retries=1, max_result_chars=12_000, tags=("toolkit", "web")),
        "extract": tool(extract, name="tavily_extract", timeout=90.0, retries=0, max_result_chars=_MAX_CHARS, tags=("toolkit", "web")),
        "crawl": tool(crawl, name="tavily_crawl", timeout=180.0, retries=0, max_result_chars=_MAX_CHARS, tags=("toolkit", "web")),
        "map": tool(map_site, name="tavily_map", timeout=180.0, retries=0, max_result_chars=_MAX_CHARS, tags=("toolkit", "web")),
    }

    return ToolBundle("tavily", made, only=o["only"], approve=o["approve"], prefix=o["prefix"] if o["prefix"] is not None else True)


# ============================================================================
# EXA
# ============================================================================


def exa(
    *,
    api_key: Any = None,
    only: Iterable[str] | None = None,
    approve: Iterable[str] | None = None,
    prefix: bool | None = None,
) -> ToolBundle:
    """Exa: ``search`` (with the best passages of each page), ``contents`` (read pages) and ``answer`` (a cited answer).

    Prices (2026-12-18): search $7 per 1,000 (up to 10 results), contents $1 per 1,000 pages, answer $5 per 1,000.
    Exa reports each call's cost, and that is what is charged.
    """
    o = _settings("exa", only=only, approve=approve, prefix=prefix)
    key = find_key(api_key, "EXA_API_KEY", what="oq.toolkit.exa()", sections=("exa",))
    endpoint = "https://api.exa.ai"

    async def run(ctx: ToolContext, path: str, body: dict[str, Any], estimate: float, label: str) -> tuple[Any, float]:
        secret = await key.get(ctx)

        async with paid(ctx, estimate, label=label) as charge:
            data = await _call("Exa", key.variable, "POST", f"{endpoint}/{path}", headers={"x-api-key": secret}, body=body)
            reported = _exa_cost(data)

            if reported is not None:
                charge.cost_usd = reported

        return data, charge.cost_usd

    async def search(
        query: str,
        ctx: ToolContext,
        max_results: int = 5,
        category: str | None = None,
        include_domains: list[str] | None = None,
        start_published_date: str | None = None,
    ) -> ToolOutput:
        """Search the web with Exa, which finds pages by meaning. Returns each page's most relevant passages.

        Args:
            query: What to look for; a description of the ideal page works well.
            max_results: How many results (1 to 25).
            category: Optional: "news", "company", "research paper", "personal site", "financial report" or "people".
            include_domains: Only these sites.
            start_published_date: Only pages published after this date (YYYY-MM-DD).
        """
        count = max(1, min(max_results, 25))
        body: dict[str, Any] = {"query": query, "numResults": count, "type": "auto", "contents": {"highlights": {"maxCharacters": 800}}}
        body.update({k: v for k, v in (("category", category), ("includeDomains", include_domains), ("startPublishedDate", start_published_date)) if v})
        data, cost = await run(ctx, "search", body, exa_estimate(count), "Exa search")
        hits = [
            {"title": r.get("title") or "", "url": r["url"], "passages": r.get("highlights") or [], **({"published": r["publishedDate"]} if r.get("publishedDate") else {})}
            for r in data.get("results", [])
            if r.get("url")
        ]

        return _sourced(hits or f"No results for {query!r}.", ((h["url"], h["title"]) for h in hits), cost)

    async def contents(urls: list[str], ctx: ToolContext) -> ToolOutput:
        """Read up to 10 web pages and return their text.

        Args:
            urls: The page addresses (at most 10).
        """
        chosen = [_public(u) for u in urls][:10]

        if not chosen:
            raise ServiceError("Give at least one address.")

        body = {"urls": chosen, "text": {"maxCharacters": _PAGE_CHARS}}
        data, cost = await run(ctx, "contents", body, 0.001 * len(chosen), "Exa contents")
        pages = _pages(data.get("results", []), text="text")
        failed = [{"url": s.get("id"), "error": (s.get("error") or {}).get("tag")} for s in data.get("statuses", []) if s.get("status") == "error"]

        return _sourced({"pages": pages, **({"failed": failed} if failed else {})}, ((p["url"], p["title"]) for p in pages), cost)

    async def answer(question: str, ctx: ToolContext) -> ToolOutput:
        """Ask Exa a question: it searches and writes a short answer with its sources.

        Args:
            question: The question, in plain words.
        """
        data, cost = await run(ctx, "answer", {"query": question}, 0.005, "Exa answer")
        cited = [{"title": c.get("title") or "", "url": c["url"]} for c in data.get("citations", []) if c.get("url")]
        text = data.get("answer")

        return _sourced({"answer": text if isinstance(text, str) else json.dumps(text), "sources": cited}, ((c["url"], c["title"]) for c in cited), cost)

    made: dict[str, FunctionTool[..., Any]] = {
        "search": tool(search, name="exa_search", timeout=30.0, retries=1, max_result_chars=15_000, tags=("toolkit", "web")),
        "contents": tool(contents, name="exa_contents", timeout=60.0, retries=0, max_result_chars=_MAX_CHARS, tags=("toolkit", "web")),
        "answer": tool(answer, name="exa_answer", timeout=60.0, retries=0, max_result_chars=8_000, tags=("toolkit", "web")),
    }

    return ToolBundle("exa", made, only=o["only"], approve=o["approve"], prefix=o["prefix"] if o["prefix"] is not None else True)


# ============================================================================
# FIRECRAWL
# ============================================================================


def firecrawl(
    *,
    api_key: Any = None,
    only: Iterable[str] | None = None,
    approve: Iterable[str] | None = None,
    prefix: bool | None = None,
    cost_per_credit: float | None = None,
    poll_every: float = 2.0,
) -> ToolBundle:
    """Firecrawl: ``scrape`` (one page, JavaScript run), ``crawl`` (a site), ``map`` (a site's addresses), ``search``
    and ``extract`` (typed data from pages, with a prompt).

    Credits (2026-12-18): scrape 1 a page, crawl 1 a page, map 1 a call, search 2 per 10 results, extract 5 a page
    (a scrape with a JSON format). Firecrawl sells credits in plans; ``cost_per_credit`` defaults to $0.005, its top-up
    price. Firecrawl reports the credits a crawl or search used, and those are charged.
    """
    o = _settings("firecrawl", only=only, approve=approve, prefix=prefix, cost_per_credit=cost_per_credit)
    key = find_key(api_key, "FIRECRAWL_API_KEY", what="oq.toolkit.firecrawl()", sections=("firecrawl",))
    price = o["cost_per_credit"] if o["cost_per_credit"] is not None else 0.005
    endpoint = "https://api.firecrawl.dev/v2"

    async def call(ctx: ToolContext, method: str, path: str, body: Any = None) -> Any:
        return await _call("Firecrawl", key.variable, method, f"{endpoint}/{path}", headers={"Authorization": f"Bearer {await key.get(ctx)}"}, body=body)

    async def scrape(url: str, ctx: ToolContext) -> ToolOutput:
        """Read one web page (JavaScript pages too) and return its main text as Markdown.

        Args:
            url: The page address.
        """
        async with paid(ctx, price, label="Firecrawl scrape"):
            data = await call(ctx, "POST", "scrape", {"url": _public(url), "formats": ["markdown"], "onlyMainContent": True})

        page = data.get("data") or {}
        meta = page.get("metadata") or {}
        title = _title(meta)
        final = meta.get("url") or meta.get("sourceURL") or url
        body = str(page.get("markdown") or "")

        return _sourced({"url": final, "title": title, "content": body[:_MAX_CHARS - 500]}, [(final, title)], price)

    async def crawl(url: str, ctx: ToolContext, limit: int = 10, prompt: str | None = None) -> ToolOutput:
        """Read many pages of one website, starting from an address and following its links.

        Args:
            url: Where to start.
            limit: Most pages to read (1 to 50).
            prompt: Optional: which pages matter, in plain words.
        """
        pages_wanted = max(1, min(limit, 50))
        body: dict[str, Any] = {"url": _public(url), "limit": pages_wanted, "scrapeOptions": {"formats": ["markdown"], "onlyMainContent": True}}

        if prompt:
            body["prompt"] = prompt

        async with paid(ctx, pages_wanted * price, label="Firecrawl crawl") as charge:
            job = await call(ctx, "POST", "crawl", body)
            status = await _wait(lambda: call(ctx, "GET", f"crawl/{job['id']}"), poll_every)
            used = status.get("creditsUsed")

            if isinstance(used, (int, float)):
                charge.cost_usd = used * price

        items = [{"url": (d.get("metadata") or {}).get("sourceURL", ""), "title": _title(d.get("metadata") or {}), "markdown": d.get("markdown")} for d in status.get("data", [])]
        pages = _pages(items, text="markdown")

        return _sourced({"status": status.get("status"), "pages": pages}, ((p["url"], p["title"]) for p in pages), charge.cost_usd)

    async def map_site(url: str, ctx: ToolContext, search: str | None = None, limit: int = 100) -> ToolOutput:
        """List the page addresses of a website (no page text), to choose what to read.

        Args:
            url: The site.
            search: Optional: words to put the most relevant addresses first.
            limit: Most addresses to return (1 to 500).
        """
        body: dict[str, Any] = {"url": _public(url), "limit": max(1, min(limit, 500)), **({"search": search} if search else {})}

        async with paid(ctx, price, label="Firecrawl map"):
            data = await call(ctx, "POST", "map", body)

        links = [link.get("url") if isinstance(link, Mapping) else link for link in data.get("links", [])]

        return _sourced({"urls": [link for link in links if link]}, (), price)

    async def search(query: str, ctx: ToolContext, max_results: int = 5) -> ToolOutput:
        """Search the web with Firecrawl. Returns pages with their address and description.

        Args:
            query: What to look for, in plain words.
            max_results: How many results (1 to 20).
        """
        count = max(1, min(max_results, 20))
        secret = await key.get(ctx)

        async with paid(ctx, 2 * _ceil(count, 10) * price, label="Firecrawl search") as charge, new_client() as http:
            hits, reported = await firecrawl_search(http, query, count, secret, price)

            if reported is not None:
                charge.cost_usd = reported

        found = [hit.model_dump(exclude_none=True) for hit in hits]

        return _sourced(found or f"No results for {query!r}.", ((h.url, h.title) for h in hits), charge.cost_usd)

    async def extract(urls: list[str], prompt: str, ctx: ToolContext, fields: dict[str, str] | None = None) -> ToolOutput:
        """Pull specific facts out of up to 5 web pages, as structured data.

        Args:
            urls: The page addresses (at most 5).
            prompt: What to extract, e.g. "the product names and prices".
            fields: Optional: the fields wanted and their type, e.g. {"name": "string", "price": "number"}.
        """
        chosen = [_public(u) for u in urls][:5]

        if not chosen:
            raise ServiceError("Give at least one address.")

        json_format: dict[str, Any] = {"type": "json", "prompt": prompt}

        if fields:
            json_format["schema"] = {"type": "object", "properties": {k: {"type": v} for k, v in fields.items()}}

        async with paid(ctx, 5 * price * len(chosen), label="Firecrawl extract"):
            found = await asyncio.gather(*(call(ctx, "POST", "scrape", {"url": u, "formats": [json_format]}) for u in chosen), return_exceptions=True)

        results, failed = [], []

        for url, item in zip(chosen, found, strict=True):
            if isinstance(item, BaseException):
                failed.append({"url": url, "error": str(item)[:200]})
            else:
                results.append({"url": url, "data": (item.get("data") or {}).get("json")})

        if not results:
            raise ServiceError(f"No page could be read: {failed}")

        return _sourced({"results": results, **({"failed": failed} if failed else {})}, ((str(r["url"]), None) for r in results), 5 * price * len(results))

    made: dict[str, FunctionTool[..., Any]] = {
        "scrape": tool(scrape, name="firecrawl_scrape", timeout=90.0, retries=1, max_result_chars=_MAX_CHARS, tags=("toolkit", "web")),
        "crawl": tool(crawl, name="firecrawl_crawl", timeout=300.0, retries=0, max_result_chars=_MAX_CHARS, tags=("toolkit", "web")),
        "map": tool(map_site, name="firecrawl_map", timeout=90.0, retries=0, max_result_chars=_MAX_CHARS, tags=("toolkit", "web")),
        "search": tool(search, name="firecrawl_search", timeout=60.0, retries=1, max_result_chars=12_000, tags=("toolkit", "web")),
        "extract": tool(extract, name="firecrawl_extract", timeout=120.0, retries=0, max_result_chars=_MAX_CHARS, tags=("toolkit", "web")),
    }

    return ToolBundle("firecrawl", made, only=o["only"], approve=o["approve"], prefix=o["prefix"] if o["prefix"] is not None else True)


def _title(meta: Mapping[str, Any]) -> str:
    title = meta.get("title") or ""

    return str(title[0] if isinstance(title, list) and title else title)


async def _wait(poll: Callable[[], Any], every: float) -> Any:
    """Poll a Firecrawl job until it ends (the tool's own timeout bounds the wait)."""
    while True:
        status = await poll()

        if status.get("status") in ("completed", "failed", "cancelled"):
            if status.get("status") != "completed" and not status.get("data"):
                raise ServiceError(f"The Firecrawl crawl {status.get('status')}.")

            return status

        await asyncio.sleep(every)


# ============================================================================
# FOR read_page(backend=...)
# ============================================================================


async def read_with_service(service: str, key: Key, url: str, ctx: Any, *, cost_per_credit: float | None) -> tuple[str, str, str, float]:
    """``(final url, title, markdown, cost)`` for one page read through Firecrawl or Tavily."""
    _public(url)

    if service == "firecrawl":
        price = cost_per_credit if cost_per_credit is not None else 0.005

        async with paid(ctx, price, label="Firecrawl scrape"):
            data = await _call(
                "Firecrawl", key.variable, "POST", "https://api.firecrawl.dev/v2/scrape",
                headers={"Authorization": f"Bearer {await key.get(ctx)}"},
                body={"url": url, "formats": ["markdown"], "onlyMainContent": True},
            )

        page = data.get("data") or {}
        meta = page.get("metadata") or {}

        return meta.get("url") or meta.get("sourceURL") or url, _title(meta), str(page.get("markdown") or ""), price

    price = cost_per_credit if cost_per_credit is not None else 0.008

    async with paid(ctx, price, label="Tavily extract") as charge:
        data = await _call(
            "Tavily", key.variable, "POST", "https://api.tavily.com/extract",
            headers={"Authorization": f"Bearer {await key.get(ctx)}"},
            body={"urls": [url], "extract_depth": "basic", "format": "markdown", "include_usage": True},
        )
        used = (data.get("usage") or {}).get("credits")

        if isinstance(used, (int, float)) and used > 0:
            charge.cost_usd = used * price

    results = data.get("results") or []

    if not results:
        failed = data.get("failed_results") or [{}]
        raise ServiceError(f"Tavily could not read {url}: {failed[0].get('error', 'no content')}.")

    return results[0].get("url") or url, "", str(results[0].get("raw_content") or ""), charge.cost_usd
