"""Research sources that need no key: Wikipedia (any language) and arXiv (papers).

    tools=[oq.toolkit.wikipedia]                       # English
    tools=[oq.toolkit.wikipedia(language="sw")]        # Swahili; also "yo", "ha", "ig", "zu", "am", "fr", "ar", ...
    tools=[oq.toolkit.arxiv(max_results=5, sort_by="date")]
"""

from __future__ import annotations

import asyncio
import re
import time
import weakref
import xml.etree.ElementTree as ET
from typing import Any, Literal
from urllib.parse import quote

import httpx2
from pydantic import BaseModel

from orqestra.core.blocks import Citation
from orqestra.core.errors import ConfigurationError
from orqestra.toolkit._net import FetchError, new_client
from orqestra.toolkit._tool import ConfigurableTool
from orqestra.tools.decorator import FunctionTool, tool
from orqestra.tools.output import ToolOutput

__all__ = ["Paper", "arxiv", "wikipedia"]

_LANGUAGE = re.compile(r"^[a-z]{2,3}(-[a-z]+)?$")


# ============================================================================
# WIKIPEDIA
# ============================================================================


def _make_wikipedia(*, language: str = "en", max_results: int = 3, name: str = "wikipedia") -> FunctionTool[..., Any]:
    if not _LANGUAGE.match(language):
        raise ConfigurationError(f"wikipedia language {language!r} must be a Wikipedia code such as 'en', 'sw', 'yo' or 'ha'.")

    if not 1 <= max_results <= 10:
        raise ConfigurationError("wikipedia max_results must be between 1 and 10.")

    async def wikipedia(query: str, language: str = language) -> ToolOutput:
        """Search Wikipedia and return the best matching articles with their summaries.

        Args:
            query: A topic, person, place or event.
            language: Wikipedia language code (en, fr, sw, yo, ha, ig, zu, am, ar, pt, ...).
        """
        lang = language.strip().lower() if _LANGUAGE.match(language.strip().lower()) else "en"
        site = f"https://{lang}.wikipedia.org"

        async with new_client() as http:
            found = await _json(http, f"{site}/w/rest.php/v1/search/page", {"q": query, "limit": max_results})
            pages = found.get("pages", [])

            if not pages:
                return ToolOutput(f"No {lang}.wikipedia.org article matches {query!r}. Try other words or another language.")

            summaries = await asyncio.gather(*(_json(http, f"{site}/api/rest_v1/page/summary/{quote(page['key'], safe='')}", {}) for page in pages), return_exceptions=True)

        articles: list[dict[str, Any]] = []

        for page, summary in zip(pages, summaries, strict=True):
            data = summary if isinstance(summary, dict) else {}
            url = data.get("content_urls", {}).get("desktop", {}).get("page") or f"{site}/wiki/{quote(page['key'])}"
            articles.append(
                {
                    "title": data.get("title") or page.get("title"),
                    "description": data.get("description") or page.get("description"),
                    "summary": (data.get("extract") or _strip_tags(page.get("excerpt") or ""))[:2500],
                    "url": url,
                }
            )

        return ToolOutput(articles, sources=[Citation(title=a["title"], url=a["url"]) for a in articles], untrusted=True)

    return tool(wikipedia, name=name, timeout=30.0, retries=1, max_result_chars=10_000, tags=("toolkit", "research"))


async def _json(http: httpx2.AsyncClient, url: str, params: dict[str, Any]) -> dict[str, Any]:
    try:
        response = await http.get(url, params=params)
    except httpx2.HTTPError as exc:
        raise FetchError(f"Wikipedia could not be reached ({type(exc).__name__}).") from exc

    if response.status_code == 404:
        return {}

    if response.status_code == 403:  # seen from some networks on 2026-12-18, for every httpx client
        raise FetchError("Wikipedia refused this automated client (HTTP 403, robot policy https://w.wiki/4wJS). Use web_search instead.")

    if response.status_code != 200:
        raise FetchError(f"Wikipedia answered HTTP {response.status_code}.")

    data = response.json()

    return data if isinstance(data, dict) else {}


def _strip_tags(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html)


wikipedia = ConfigurableTool(_make_wikipedia, section="wikipedia")
"""Search Wikipedia in any language. Call it to configure: ``wikipedia(language="sw", max_results=5)``."""


# ============================================================================
# ARXIV
# ============================================================================


class Paper(BaseModel):
    """A paper, the same shape whichever source found it."""

    id: str
    title: str
    authors: list[str]
    year: int | None = None
    published: str | None = None
    abstract: str = ""
    url: str
    pdf_url: str | None = None
    categories: list[str] = []
    source: str = ""


_ATOM = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_last_arxiv_call = 0.0
_arxiv_gate: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = weakref.WeakKeyDictionary()


def _retry_after(value: str | None, *, cap: float) -> float:
    """Seconds from a ``Retry-After`` header (a number of seconds), at most ``cap``; 5 when absent or a date."""
    try:
        return max(0.0, min(float(value or ""), cap))
    except ValueError:
        return 5.0


async def _wait_for_arxiv() -> None:
    """arXiv asks for one request every three seconds; calls in this process queue for it."""
    global _last_arxiv_call
    loop = asyncio.get_running_loop()
    lock = _arxiv_gate.get(loop)

    if lock is None:
        lock = _arxiv_gate[loop] = asyncio.Lock()

    async with lock:
        wait = 3.0 - (time.monotonic() - _last_arxiv_call)

        if wait > 0:
            await asyncio.sleep(wait)

        _last_arxiv_call = time.monotonic()


def _make_arxiv(
    *, max_results: int = 5, sort_by: Literal["relevance", "date"] = "relevance", categories: tuple[str, ...] | list[str] = (), name: str = "arxiv"
) -> FunctionTool[..., Any]:
    if not 1 <= max_results <= 30:
        raise ConfigurationError("arxiv max_results must be between 1 and 30.")

    if sort_by not in ("relevance", "date"):
        raise ConfigurationError("arxiv sort_by must be 'relevance' or 'date'.")

    fixed = tuple(categories)

    async def arxiv(query: str, max_results: int = max_results) -> ToolOutput:
        """Search arXiv for research papers. Returns title, authors, year, abstract and links.

        Args:
            query: Topic words, e.g. "speech recognition Yoruba low-resource".
            max_results: How many papers (1 to 30).
        """
        words = " AND ".join(f"all:{word}" for word in re.findall(r"[\w-]+", query)[:12])

        if not words:
            raise FetchError("The query has no words to search for.")

        if fixed:
            words = f"({words}) AND ({' OR '.join(f'cat:{c}' for c in fixed)})"

        params: dict[str, Any] = {
            "search_query": words,
            "start": 0,
            "max_results": max(1, min(max_results, 30)),
            "sortBy": "submittedDate" if sort_by == "date" else "relevance",
            "sortOrder": "descending",
        }
        async with new_client(timeout=40.0) as http:
            for attempt in range(2):  # arXiv asks busy callers to wait: honour it once, briefly
                await _wait_for_arxiv()

                try:
                    response = await http.get("https://export.arxiv.org/api/query", params=params)
                except httpx2.HTTPError as exc:
                    raise FetchError(f"arXiv could not be reached ({type(exc).__name__}).") from exc

                if response.status_code not in (429, 503) or attempt:
                    break

                await asyncio.sleep(_retry_after(response.headers.get("retry-after"), cap=20.0))

        if response.status_code != 200:
            raise FetchError(f"arXiv answered HTTP {response.status_code}{' (rate limited: wait a minute)' if response.status_code in (429, 503) else ''}.")

        papers = parse_arxiv(response.text)

        if not papers:
            return ToolOutput(f"No arXiv papers match {query!r}. Try fewer or more general words.")

        return ToolOutput(
            [paper.model_dump(exclude_none=True) for paper in papers],
            sources=[Citation(title=paper.title, url=paper.url) for paper in papers],
            untrusted=True,
        )

    return tool(arxiv, name=name, timeout=60.0, retries=1, max_result_chars=20_000, tags=("toolkit", "research"))


def parse_arxiv(feed: str) -> list[Paper]:
    """Papers from an arXiv Atom feed."""
    root = ET.fromstring(feed)  # arXiv's own API response
    papers: list[Paper] = []

    for entry in root.findall("atom:entry", _ATOM):
        link = entry.findtext("atom:id", "", _ATOM).strip()
        pdf = next((item.get("href") for item in entry.findall("atom:link", _ATOM) if item.get("title") == "pdf"), None)
        published = entry.findtext("atom:published", "", _ATOM).strip() or None

        papers.append(
            Paper(
                id=link.rsplit("/abs/", 1)[-1],
                title=" ".join(entry.findtext("atom:title", "", _ATOM).split()),
                authors=[" ".join((a.findtext("atom:name", "", _ATOM) or "").split()) for a in entry.findall("atom:author", _ATOM)],
                year=int(published[:4]) if published and published[:4].isdigit() else None,
                published=published[:10] if published else None,
                abstract=" ".join(entry.findtext("atom:summary", "", _ATOM).split())[:3000],
                url=link,
                pdf_url=pdf,
                categories=[c.get("term", "") for c in entry.findall("atom:category", _ATOM) if c.get("term")],
                source="arxiv",
            )
        )

    return [paper for paper in papers if paper.title and paper.url]


arxiv = ConfigurableTool(_make_arxiv, section="arxiv")
"""Search arXiv papers (no key). Call it to configure: ``arxiv(max_results=10, sort_by="date", categories=["cs.CL"])``."""
