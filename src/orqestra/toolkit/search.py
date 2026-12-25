"""``web_search``: one tool, several search services behind it.

    tools=[oq.toolkit.web_search]                                    # Tavily if TAVILY_API_KEY is set, else DuckDuckGo
    tools=[oq.toolkit.web_search(backend="tavily", max_results=5)]   # TAVILY_API_KEY; each search charged to the budget
    tools=[oq.toolkit.web_search(backend="duckduckgo")]              # no key, no cost, but often refuses automated use

DuckDuckGo has no search API: its results page refuses automated readers on many networks (it answered every request
with a bot check, HTTP 202, when this was written, 2026-12-18). So ``auto`` tries, in order: a keyed service (Tavily,
Exa, Brave, Firecrawl), your SearXNG server (``SEARXNG_URL``), DuckDuckGo, and when DuckDuckGo refuses, Wikipedia's
search API (keyless and reliable, but encyclopedia articles only; each hit says ``source="wikipedia"``).

Results are ``SearchHit`` objects (title, url, snippet, published, source), shown to the model as untrusted content and
kept as the run's citations. A backend is any object with ``name``, ``cost_per_search`` and an async ``search`` method,
so your own (an intranet search, SearXNG) plugs in: ``web_search(backend=MySearch())``.
"""

from __future__ import annotations

import os
from html.parser import HTMLParser
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable
from urllib.parse import parse_qs, urlsplit

import httpx2
from pydantic import BaseModel

from orqestra.core.blocks import Citation
from orqestra.core.errors import ConfigurationError
from orqestra.core.protocols import ToolContext
from orqestra.toolkit._net import new_client
from orqestra.toolkit._tool import ConfigurableTool, configured, find_key
from orqestra.tools.decorator import FunctionTool, tool
from orqestra.tools.output import ToolOutput, paid

__all__ = ["Auto", "Brave", "DuckDuckGo", "Exa", "Firecrawl", "SearXNG", "SearchBackend", "SearchError", "SearchHit", "Tavily", "web_search"]


class SearchHit(BaseModel):
    """One search result."""

    title: str
    url: str
    snippet: str = ""
    published: str | None = None
    source: str = ""


class SearchError(Exception):
    """The search service failed. The message is written for the model to read."""


@runtime_checkable
class SearchBackend(Protocol):
    """A search service. ``cost_per_search`` in US dollars (``None``: unknown, ``0``: free)."""

    name: str
    cost_per_search: float | None

    async def search(self, http: httpx2.AsyncClient, query: str, max_results: int) -> list[SearchHit]: ...


# ============================================================================
# DUCKDUCKGO (no key)
# ============================================================================


class DuckDuckGo:
    """DuckDuckGo's HTML results page. No key and no cost, but it rate-limits busy callers: use a keyed service for
    production traffic.

    Args:
        region: e.g. ``"ng-en"``, ``"ke-en"``, ``"za-en"``, ``"fr-fr"`` (``"wt-wt"``: no region).
    """

    name = "duckduckgo"
    cost_per_search: float | None = 0.0

    def __init__(self, region: str = "wt-wt") -> None:
        self.region = region

    async def search(self, http: httpx2.AsyncClient, query: str, max_results: int) -> list[SearchHit]:
        try:
            response = await http.post("https://html.duckduckgo.com/html/", data={"q": query, "kl": self.region})
        except httpx2.HTTPError as exc:
            raise SearchError(f"DuckDuckGo could not be reached ({type(exc).__name__}).") from exc

        if response.status_code != 200 or "anomaly" in response.text[:5000].lower():
            raise SearchError(
                f"DuckDuckGo refused the search (HTTP {response.status_code}, probably rate limiting). Wait a little, "
                "or configure web_search(backend='tavily')."
            )

        parser = _DuckDuckGoPage()
        parser.feed(response.text)

        return [SearchHit(title=t, url=u, snippet=s, source=self.name) for t, u, s in parser.results[:max_results]]


class _DuckDuckGoPage(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[tuple[str, str, str]] = []
        self._field: str | None = None
        self._title = ""
        self._url = ""
        self._snippet = ""
        self._ad = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key: value or "" for key, value in attrs}
        classes = values.get("class", "").split()

        if tag == "div" and "result" in classes:
            self._flush()
            self._ad = "result--ad" in classes
        elif tag == "a" and "result__a" in classes:
            self._field, self._title, self._url = "title", "", _real_url(values.get("href", ""))
        elif "result__snippet" in classes:
            self._field, self._snippet = "snippet", ""

    def handle_endtag(self, tag: str) -> None:
        if tag in ("a", "td", "div") and self._field is not None:
            self._field = None

    def handle_data(self, data: str) -> None:
        if self._field == "title":
            self._title += data
        elif self._field == "snippet":
            self._snippet += data

    def close(self) -> None:
        super().close()
        self._flush()

    def feed(self, data: str) -> None:
        super().feed(data)
        self._flush()

    def _flush(self) -> None:
        fresh = all(url != self._url for _, url, _ in self.results)

        if self._title.strip() and self._url.startswith("http") and not self._ad and fresh:
            self.results.append((" ".join(self._title.split()), self._url, " ".join(self._snippet.split())))

        self._title = self._url = self._snippet = ""


def _real_url(href: str) -> str:
    """DuckDuckGo links go through a redirect (``//duckduckgo.com/l/?uddg=<the real address>``)."""
    if href.startswith("//"):
        href = "https:" + href

    parts = urlsplit(href)

    if parts.hostname and parts.hostname.endswith("duckduckgo.com") and parts.path.startswith("/l/"):
        return parse_qs(parts.query).get("uddg", [""])[0]

    return href


# ============================================================================
# KEYED SERVICES
# ============================================================================


class _ServiceFailure:
    def __init__(self, name: str, variable: str) -> None:
        self.name, self.variable = name.title(), variable

    def fail(self, response: httpx2.Response) -> SearchError:
        code = response.status_code

        if code in (401, 403, 422):
            return SearchError(f"{self.name} refused the key (HTTP {code}). Check {self.variable}.")

        if code == 402 or code in (432, 433):
            return SearchError(f"{self.name}: the plan's credits or limit are used up (HTTP {code}).")

        if code == 429:
            return SearchError(f"{self.name} is rate limiting (HTTP 429). Wait a little and try again.")

        return SearchError(f"{self.name} failed (HTTP {code}).")


class _Service:
    """A keyed search service. ``search`` follows the backend protocol; the tool calls ``_search`` with the key for
    the run (per-user keys) and learns what the call really cost when the service reports it."""

    name = ""
    variable = ""

    def __init__(self, api_key: Any = None) -> None:
        self.key = find_key(api_key, self.variable, what=f'backend="{self.name}"', sections=("web_search", self.name))

    def estimate(self, max_results: int) -> float | None:
        """The price reserved before a search, in US dollars."""
        raise NotImplementedError

    async def _search(self, http: httpx2.AsyncClient, query: str, max_results: int, key: str) -> tuple[list[SearchHit], float | None]:
        raise NotImplementedError

    @property
    def cost_per_search(self) -> float | None:
        return self.estimate(10)

    async def search(self, http: httpx2.AsyncClient, query: str, max_results: int) -> list[SearchHit]:
        hits, _ = await self._search(http, query, max_results, await self.key.get(None))

        return hits

    def _fail(self, response: httpx2.Response) -> SearchError:
        return _ServiceFailure(self.name, self.variable).fail(response)

    async def _post(self, http: httpx2.AsyncClient, url: str, body: dict[str, Any], headers: dict[str, str]) -> Any:
        try:
            response = await http.post(url, json=body, headers=headers)
        except httpx2.HTTPError as exc:
            raise SearchError(f"{self.name.title()} could not be reached ({type(exc).__name__}).") from exc

        if response.status_code != 200:
            raise self._fail(response)

        return response.json()

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class Tavily(_Service):
    """Tavily's search API, made for agents. Needs ``TAVILY_API_KEY`` (or ``api_key=``).

    Prices checked 2026-12-18 at https://docs.tavily.com/documentation/api-credits: a basic search is 1 credit,
    pay-as-you-go credits cost $0.008. Searches are sent as ``search_depth="basic"`` so Tavily never upgrades one to a
    2-credit advanced search on its own. Plans with cheaper credits: pass ``cost_per_credit=``.

    Args:
        api_key: The key (default: ``llm.yml``, then ``TAVILY_API_KEY``).
        topic: ``"general"`` or ``"news"`` (news results carry a date).
        cost_per_credit: What one credit costs you, in US dollars.
    """

    name = "tavily"
    variable = "TAVILY_API_KEY"

    def __init__(self, api_key: Any = None, *, topic: str = "general", cost_per_credit: float = 0.008, cost_per_search: float | None = None) -> None:
        super().__init__(api_key)
        self.topic = topic
        self.cost_per_credit = cost_per_search if cost_per_search is not None else cost_per_credit

    def estimate(self, max_results: int) -> float | None:
        return self.cost_per_credit

    async def _search(self, http: httpx2.AsyncClient, query: str, max_results: int, key: str) -> tuple[list[SearchHit], float | None]:
        body = {"query": query, "max_results": max_results, "search_depth": "basic", "topic": self.topic, "auto_parameters": False, "include_usage": True}
        data = await self._post(http, "https://api.tavily.com/search", body, {"Authorization": f"Bearer {key}"})
        credits = (data.get("usage") or {}).get("credits")
        hits = [
            SearchHit(
                title=item.get("title") or item.get("url", ""),
                url=item.get("url", ""),
                snippet=(item.get("content") or "")[:1000],
                published=item.get("published_date"),
                source=self.name,
            )
            for item in data.get("results", [])
            if item.get("url")
        ][:max_results]

        return hits, credits * self.cost_per_credit if isinstance(credits, (int, float)) and credits > 0 else None

    def __repr__(self) -> str:
        return f"Tavily(topic={self.topic!r})"


class Exa(_Service):
    """Exa's search API (``EXA_API_KEY``). Results carry the most relevant passages of each page.

    Prices checked 2026-12-18 at https://exa.ai/pricing: an ``auto`` search is $7 per 1,000 for up to 10 results,
    $1 per 1,000 for each result above 10, and passages are $1 per 1,000 pages. Exa reports each call's cost, and that
    is what is charged.
    """

    name = "exa"
    variable = "EXA_API_KEY"

    def __init__(self, api_key: Any = None, *, search_type: str = "auto") -> None:
        super().__init__(api_key)
        self.search_type = search_type

    def estimate(self, max_results: int) -> float | None:
        return exa_estimate(max_results)

    async def _search(self, http: httpx2.AsyncClient, query: str, max_results: int, key: str) -> tuple[list[SearchHit], float | None]:
        body = {"query": query, "numResults": max_results, "type": self.search_type, "contents": {"highlights": {"maxCharacters": 600}}}
        data = await self._post(http, "https://api.exa.ai/search", body, {"x-api-key": key})
        hits = [
            SearchHit(
                title=item.get("title") or item.get("url", ""),
                url=item["url"],
                snippet=" ... ".join(item.get("highlights") or [])[:1000] or (item.get("text") or "")[:1000],
                published=item.get("publishedDate"),
                source=self.name,
            )
            for item in data.get("results", [])
            if item.get("url")
        ][:max_results]

        return hits, _exa_cost(data)


def exa_estimate(max_results: int) -> float:
    """Exa's list price for a search with passages: $7 per 1,000 up to 10 results, $1 per 1,000 results above that,
    passages $1 per 1,000 pages (https://exa.ai/pricing, 2026-12-18)."""
    return 0.007 + 0.001 * max(0, max_results - 10) + 0.001 * max_results


def _exa_cost(data: Mapping[str, Any]) -> float | None:
    total = (data.get("costDollars") or {}).get("total")

    return float(total) if isinstance(total, (int, float)) else None


class Brave(_Service):
    """Brave's own web index (``BRAVE_API_KEY``).

    Price checked 2026-12-18 at https://api-dashboard.search.brave.com/documentation/pricing: $5 per 1,000 requests,
    with $5 of free credit a month.

    Args:
        country: Two letters (``"NG"``, ``"KE"``, ``"ZA"``) or ``"ALL"``.
        search_lang: Result language (``"en"``, ``"fr"`` ...).
    """

    name = "brave"
    variable = "BRAVE_API_KEY"

    def __init__(self, api_key: Any = None, *, country: str | None = None, search_lang: str | None = None, cost_per_search: float = 0.005) -> None:
        super().__init__(api_key)
        self.country = country
        self.search_lang = search_lang
        self.price = cost_per_search

    def estimate(self, max_results: int) -> float | None:
        return self.price

    async def _search(self, http: httpx2.AsyncClient, query: str, max_results: int, key: str) -> tuple[list[SearchHit], float | None]:
        params: dict[str, Any] = {"q": query[:600], "count": min(max_results, 20)}
        params.update({k: v for k, v in (("country", self.country), ("search_lang", self.search_lang)) if v})

        try:
            response = await http.get(
                "https://api.search.brave.com/res/v1/web/search",
                params=params,
                headers={"X-Subscription-Token": key, "Accept": "application/json"},
            )
        except httpx2.HTTPError as exc:
            raise SearchError(f"Brave could not be reached ({type(exc).__name__}).") from exc

        if response.status_code != 200:
            raise self._fail(response)

        hits = [
            SearchHit(
                title=item.get("title") or item.get("url", ""),
                url=item["url"],
                snippet=_plain(item.get("description") or "")[:1000],
                published=item.get("page_age") or item.get("age"),
                source=self.name,
            )
            for item in (response.json().get("web") or {}).get("results", [])
            if item.get("url")
        ][:max_results]

        return hits, None


class Firecrawl(_Service):
    """Firecrawl's search (``FIRECRAWL_API_KEY``), v2 API.

    Prices checked 2026-12-18 at https://www.firecrawl.dev/pricing: a search is 2 credits per 10 results. Firecrawl
    sells credits in plans, not at one price; ``cost_per_credit`` defaults to $0.005 (its top-up price, 1,000 credits
    for $5). Firecrawl reports the credits each call used, and those are charged.
    """

    name = "firecrawl"
    variable = "FIRECRAWL_API_KEY"

    def __init__(self, api_key: Any = None, *, cost_per_credit: float = 0.005) -> None:
        super().__init__(api_key)
        self.cost_per_credit = cost_per_credit

    def estimate(self, max_results: int) -> float | None:
        return 2 * -(-max_results // 10) * self.cost_per_credit

    async def _search(self, http: httpx2.AsyncClient, query: str, max_results: int, key: str) -> tuple[list[SearchHit], float | None]:
        return await firecrawl_search(http, query, max_results, key, self.cost_per_credit)


async def firecrawl_search(http: httpx2.AsyncClient, query: str, max_results: int, key: str, cost_per_credit: float) -> tuple[list[SearchHit], float | None]:
    """Firecrawl's v2 search: the hits and their reported cost."""
    try:
        response = await http.post("https://api.firecrawl.dev/v2/search", json={"query": query[:500], "limit": max_results}, headers={"Authorization": f"Bearer {key}"})
    except httpx2.HTTPError as exc:
        raise SearchError(f"Firecrawl could not be reached ({type(exc).__name__}).") from exc

    if response.status_code != 200:
        raise _ServiceFailure("firecrawl", "FIRECRAWL_API_KEY").fail(response)

    data = response.json()
    found = data.get("data") or {}
    items = found.get("web", []) if isinstance(found, Mapping) else found
    hits = [
        SearchHit(title=item.get("title") or item["url"], url=item["url"], snippet=(item.get("description") or "")[:1000], source="firecrawl")
        for item in items
        if isinstance(item, Mapping) and item.get("url")
    ][:max_results]
    credits = data.get("creditsUsed")

    return hits, credits * cost_per_credit if isinstance(credits, (int, float)) else None


class SearXNG:
    """Your own SearXNG server: no key and no cost. Its JSON output must be switched on (``search: formats: [html,
    json]`` in its ``settings.yml``); most public servers have it off.

    Args:
        base_url: The server, e.g. ``"http://localhost:8888"``.
        language: e.g. ``"en"``, ``"sw"``, ``"fr"``.
    """

    name = "searxng"
    cost_per_search: float | None = 0.0

    def __init__(self, base_url: str | None = None, *, language: str | None = None) -> None:
        url = base_url or (entry.base_url if (entry := configured("web_search", "searxng")) is not None else None) or os.environ.get("SEARXNG_URL")

        if not url:
            raise ConfigurationError('SEARXNG_URL is not set (backend="searxng"). Pass base_url="http://your-server", or set it in llm.yml or the environment.')

        self.base_url = url.rstrip("/")
        self.language = language

    async def search(self, http: httpx2.AsyncClient, query: str, max_results: int) -> list[SearchHit]:
        params = {"q": query, "format": "json", **({"language": self.language} if self.language else {})}

        try:
            response = await http.get(f"{self.base_url}/search", params=params)
        except httpx2.HTTPError as exc:
            raise SearchError(f"The SearXNG server could not be reached ({type(exc).__name__}).") from exc

        if response.status_code == 403:
            raise SearchError("The SearXNG server refused JSON (HTTP 403): add json to search: formats: in its settings.yml.")

        if response.status_code != 200:
            raise SearchError(f"The SearXNG server failed (HTTP {response.status_code}).")

        return [
            SearchHit(
                title=item.get("title") or item["url"],
                url=item["url"],
                snippet=(item.get("content") or "")[:1000],
                published=item.get("publishedDate"),
                source=f"searxng/{item.get('engine', '')}".rstrip("/"),
            )
            for item in response.json().get("results", [])
            if item.get("url")
        ][:max_results]

    def __repr__(self) -> str:
        return f"SearXNG({self.base_url!r})"


def _plain(text: str) -> str:
    """Brave marks matches with <strong>."""
    return text.replace("<strong>", "").replace("</strong>", "")


_KEYED: tuple[type[_Service], ...] = (Tavily, Exa, Brave, Firecrawl)


class Wikipedia:
    """Wikipedia's own search API: no key, no cost, works where DuckDuckGo refuses; articles only, not the open web.

    Args:
        language: The Wikipedia to search: ``"en"``, ``"sw"`` (Swahili), ``"yo"`` (Yoruba), ``"ha"``, ``"ig"``,
            ``"am"``, ``"zu"``, ``"fr"``...
    """

    name = "wikipedia"
    cost_per_search: float | None = 0.0

    def __init__(self, language: str = "en") -> None:
        if not language.replace("-", "").isalpha():
            raise ValueError(f"Not a Wikipedia language code: {language!r}")

        self.language = language

    async def search(self, http: httpx2.AsyncClient, query: str, max_results: int) -> list[SearchHit]:
        params: dict[str, str | int] = {"action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": max(1, min(max_results, 20)), "utf8": 1}
        base = f"https://{self.language}.wikipedia.org"

        try:
            response = await http.get(f"{base}/w/api.php", params=params)
        except httpx2.HTTPError as exc:
            raise SearchError(f"Wikipedia could not be reached ({type(exc).__name__}).") from exc

        if response.status_code == 403:  # seen from some networks on 2026-12-18, for every httpx client
            raise SearchError("Wikipedia refused this automated client (HTTP 403, robot policy https://w.wiki/4wJS).")

        if response.status_code != 200:
            raise SearchError(f"Wikipedia search failed (HTTP {response.status_code}).")

        found = (response.json().get("query") or {}).get("search") or []

        return [
            SearchHit(
                title=item["title"],
                url=f"{base}/wiki/" + item["title"].replace(" ", "_"),
                snippet=" ".join(_tagless(item.get("snippet") or "").split()),
                published=item.get("timestamp"),
                source=self.name,
            )
            for item in found
            if isinstance(item, dict) and item.get("title")
        ][:max_results]

    def __repr__(self) -> str:
        return f"Wikipedia({self.language!r})"


def _tagless(text: str) -> str:
    """Wikipedia marks matches with <span class="searchmatch">."""
    parser = _Text()
    parser.feed(text)
    parser.close()

    return "".join(parser.parts)


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


class Auto:
    """The first service with a key (Tavily, Exa, Brave, Firecrawl; from ``llm.yml`` or the environment), then your
    SearXNG server if ``SEARXNG_URL`` is set, otherwise DuckDuckGo, and Wikipedia when DuckDuckGo refuses. Decided at
    each search, so setting a key later works, and importing the toolkit never needs one."""

    name = "auto"

    def __init__(self) -> None:
        self._duckduckgo = DuckDuckGo()
        self._wikipedia = Wikipedia()

    @property
    def cost_per_search(self) -> float | None:
        price: float | None = self.pick().cost_per_search

        return price

    def pick(self) -> Any:
        """Looked up at every search (a key set or removed later counts; building one is cheap)."""
        for kind in (*_KEYED, SearXNG):
            try:
                return kind()
            except ConfigurationError:
                continue

        return self._duckduckgo

    async def search(self, http: httpx2.AsyncClient, query: str, max_results: int) -> list[SearchHit]:
        chosen = self.pick()

        try:
            return list(await chosen.search(http, query, max_results))
        except SearchError as refused:
            if chosen is not self._duckduckgo:  # a configured service failed: say so rather than hide it
                raise

            try:  # DuckDuckGo refused (a bot check): articles are better than nothing
                return await self._wikipedia.search(http, query, max_results)
            except SearchError:
                raise refused from None  # its message says what to set up


_BACKENDS: dict[str, type[Any]] = {
    "auto": Auto,
    "duckduckgo": DuckDuckGo,
    "tavily": Tavily,
    "exa": Exa,
    "brave": Brave,
    "firecrawl": Firecrawl,
    "searxng": SearXNG,
    "wikipedia": Wikipedia,
}


def _backend(backend: str | SearchBackend, api_key: Any, base_url: str | None = None) -> Any:
    if not isinstance(backend, str):
        if not isinstance(backend, SearchBackend):
            raise ConfigurationError(f"web_search backend {backend!r} needs name, cost_per_search and an async search(http, query, max_results).")

        return backend

    kind = _BACKENDS.get(backend.lower())

    if kind is None:
        raise ConfigurationError(f"Unknown web_search backend {backend!r}. Choose one of {sorted(_BACKENDS)}, or pass a backend object.")

    if kind is SearXNG:
        return SearXNG(base_url)

    if issubclass(kind, _Service):
        return kind(api_key)

    if kind is Auto and api_key is not None:
        return Tavily(api_key)

    if api_key is not None:
        raise ConfigurationError(f"web_search backend {backend!r} takes no api_key.")

    return kind()


# ============================================================================
# THE TOOL
# ============================================================================


def _make(
    *,
    backend: str | SearchBackend = "auto",
    max_results: int = 5,
    api_key: Any = None,
    base_url: str | None = None,
    name: str = "web_search",
) -> FunctionTool[..., Any]:
    if not 1 <= max_results <= 20:
        raise ConfigurationError("web_search max_results must be between 1 and 20.")

    chosen = _backend(backend, api_key, base_url)

    async def web_search(query: str, ctx: ToolContext, max_results: int = max_results) -> ToolOutput:
        """Search the web. Returns the best matching pages with their address and a short extract.

        Args:
            query: What to look for, in plain words. Add a country or a year when it matters.
            max_results: How many results to return (1 to 20).
        """
        count = max(1, min(max_results, 20))

        if not query.strip():
            raise SearchError("The query is empty: say what to search for.")

        engine = chosen.pick() if isinstance(chosen, Auto) else chosen
        cost: float | None

        async with new_client() as http:
            if isinstance(engine, _Service):
                key = await engine.key.get(ctx)

                async with paid(ctx, engine.estimate(count) or 0.0, label=f"{engine.name.title()} search") as charge:
                    hits, reported = await engine._search(http, query, count, key)
                    charge.cost_usd = reported if reported is not None else charge.cost_usd

                cost = charge.cost_usd
            elif engine.cost_per_search:
                async with paid(ctx, engine.cost_per_search, label=f"{engine.name} search"):
                    hits = await engine.search(http, query, count)

                cost = engine.cost_per_search
            else:
                try:
                    hits = await (chosen.search(http, query, count) if isinstance(chosen, Auto) and engine is chosen._duckduckgo else engine.search(http, query, count))
                except SearchError as exc:
                    if isinstance(chosen, Auto):
                        raise SearchError(
                            f"{exc} No search service is configured: set TAVILY_API_KEY (free tier available), or "
                            "SEARXNG_URL for your own server."
                        ) from exc

                    raise

                cost = None

        if not hits:
            return ToolOutput(f"No results for {query!r}. Try other words.", cost_usd=cost or None)

        return ToolOutput(
            [hit.model_dump(exclude_none=True) for hit in hits],
            sources=[Citation(title=hit.title, url=hit.url) for hit in hits],
            untrusted=True,
            cost_usd=cost or None,
        )

    return tool(web_search, name=name, timeout=30.0, retries=1, max_result_chars=12_000, tags=("toolkit", "web"))


web_search = ConfigurableTool(_make, section="web_search")
"""Search the web (Tavily when ``TAVILY_API_KEY`` is set, else DuckDuckGo). Configure: ``web_search(backend="tavily")``."""
