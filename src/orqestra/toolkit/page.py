"""``read_page``: fetch a web page and give the model its readable text, as Markdown.

    tools=[oq.toolkit.read_page]                                  # 12,000 characters, public sites only
    tools=[oq.toolkit.read_page(max_chars=30_000)]

* Only public http(s) addresses; every redirect is checked again (see ``_net``).
* At most ``max_bytes`` are downloaded; the text given to the model is cut at ``max_chars`` (the model can ask for a
  later part with ``start``).
* ``robots.txt`` is respected by default (``respect_robots=False`` to turn it off for sites you own).
* The page is shown to the model as untrusted content, and its address becomes a citation of the run.
* HTML, plain text, Markdown and JSON are read. PDFs need ``pip install pypdf`` (``allow_pdf=False`` refuses them).
* ``backend="firecrawl"`` or ``"tavily"`` reads through that service instead (pages that need JavaScript, sites that
  refuse plain readers): paid, charged to the run's budget, key from ``api_key=``, ``llm.yml`` or the environment.
"""

from __future__ import annotations

import io
import json
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

from orqestra.core.blocks import Citation
from orqestra.core.errors import ConfigurationError
from orqestra.core.protocols import ToolContext
from orqestra.toolkit._html import html_to_markdown
from orqestra.toolkit._net import USER_AGENT, FetchError, fetch, new_client
from orqestra.toolkit._tool import ConfigurableTool, find_key
from orqestra.toolkit.bundles import read_with_service
from orqestra.tools.decorator import FunctionTool, tool
from orqestra.tools.output import ToolOutput

__all__ = ["read_page"]

_TEXT_TYPES = ("text/plain", "text/markdown", "application/json", "text/csv", "application/xml", "text/xml")


def _make(
    *,
    max_chars: int = 12_000,
    max_bytes: int = 5_000_000,
    respect_robots: bool = True,
    allow_private: bool = False,
    allow_pdf: bool = True,
    backend: str = "direct",
    api_key: Any = None,
    cost_per_credit: float | None = None,
    name: str = "read_page",
) -> FunctionTool[..., Any]:
    if max_chars < 500 or max_bytes < 10_000:
        raise ConfigurationError("read_page needs max_chars of at least 500 and max_bytes of at least 10,000.")

    if backend not in ("direct", "firecrawl", "tavily"):
        raise ConfigurationError(f'Unknown read_page backend {backend!r}: choose "direct", "firecrawl" or "tavily".')

    variable = {"firecrawl": "FIRECRAWL_API_KEY", "tavily": "TAVILY_API_KEY"}.get(backend)
    key = find_key(api_key, variable, what=f'read_page backend="{backend}"', sections=("read_page", backend)) if variable else None

    if key is None and api_key is not None:
        raise ConfigurationError('read_page takes api_key= only with backend="firecrawl" or "tavily".')

    async def read_page(url: str, ctx: ToolContext, start: int = 0) -> ToolOutput:
        """Read a web page and return its main text as Markdown, with the page title.

        Args:
            url: The full address, starting with https:// or http://.
            start: Where to start reading, in characters. Use it to read the next part of a long page.
        """
        cost: float | None = None
        truncated = False

        if key is not None:
            final, title, text, cost = await read_with_service(backend, key, url, ctx, cost_per_credit=cost_per_credit)
        else:
            async with new_client() as http:
                if respect_robots and not await _robots_allow(http, url, allow_private=allow_private):
                    raise FetchError(f"{url} asks automated readers not to fetch this page (robots.txt).")

                page = await fetch(http, url, max_bytes=max_bytes, allow_private=allow_private, headers={"Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5"})

            if not allow_pdf and (page.content_type.lower().startswith("application/pdf") or page.body[:5] == b"%PDF-"):
                raise FetchError(f"{page.url} is a PDF, and this read_page does not read PDFs.")

            title, text = _readable(page.body, page.content_type, page.url)
            final, truncated = page.url, page.truncated

        if not text.strip():
            raise FetchError(f"{final} has no readable text (it may need JavaScript, or be an image or a download).")

        offset = max(start, 0)
        part = text[offset : offset + max_chars]
        rest = len(text) - offset - len(part)
        note = f"\n\n[{rest} more characters: call read_page again with start={offset + len(part)}]" if rest > 0 else ""

        if truncated:
            note += f"\n\n[the page was larger than {max_bytes:,} bytes; only the first part was downloaded]"

        body = {"url": final, "title": title, "content": part + note}

        return ToolOutput(body, sources=[Citation(title=title or None, url=final)], untrusted=True, cost_usd=cost)

    return tool(read_page, name=name, timeout=45.0, retries=1, max_result_chars=max_chars + 2_000, tags=("toolkit", "web"))


def _readable(body: bytes, content_type: str, url: str) -> tuple[str, str]:
    kind = content_type.split(";")[0].strip().lower()
    charset = _charset(content_type)

    if kind == "application/pdf" or body[:5] == b"%PDF-":
        return _pdf(body, url)

    if kind in _TEXT_TYPES:
        text = body.decode(charset, errors="replace")

        if kind == "application/json":
            try:
                text = json.dumps(json.loads(text), ensure_ascii=False, indent=1)
            except ValueError:
                pass

        return urlsplit(url).path.rsplit("/", 1)[-1], text

    if kind in ("text/html", "application/xhtml+xml", "") or body.lstrip()[:15].lower().startswith((b"<!doctype", b"<html")):
        page = html_to_markdown(body.decode(charset, errors="replace"), base_url=url)
        return page.title, page.markdown

    raise FetchError(f"{url} is a {kind} file, which read_page cannot read.")


def _pdf(body: bytes, url: str) -> tuple[str, str]:
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found, unused-ignore]
    except ImportError as exc:
        raise FetchError(f"{url} is a PDF; reading PDFs needs pypdf (pip install pypdf).") from exc

    reader = PdfReader(io.BytesIO(body))
    pages = [f"[page {number}]\n{(page.extract_text() or '').strip()}" for number, page in enumerate(reader.pages, start=1)]
    info = reader.metadata
    title = str((info.get("/Title") if info is not None else None) or urlsplit(url).path.rsplit("/", 1)[-1])

    return title, "\n\n".join(pages)


def _charset(content_type: str) -> str:
    for part in content_type.split(";")[1:]:
        key, _, value = part.strip().partition("=")

        if key.lower() == "charset" and value:
            return value.strip("\"'")

    return "utf-8"


async def _robots_allow(http: Any, url: str, *, allow_private: bool) -> bool:
    """Whether robots.txt lets us read ``url``. An unreadable robots.txt allows (as browsers and search engines do)."""
    parts = urlsplit(url)
    robots_url = urlunsplit((parts.scheme, parts.netloc, "/robots.txt", "", ""))

    try:
        robots = await fetch(http, robots_url, max_bytes=500_000, allow_private=allow_private)
    except FetchError as exc:
        if "private or special address" in str(exc):
            raise

        return True

    parser = RobotFileParser()
    parser.parse(robots.body.decode("utf-8", errors="replace").splitlines())

    return parser.can_fetch(USER_AGENT, url)  # our own rules if the site names us, else the rules for every reader


read_page = ConfigurableTool(_make, section="read_page")
"""Read a web page as Markdown. Call it to configure: ``read_page(max_chars=30_000)``."""
