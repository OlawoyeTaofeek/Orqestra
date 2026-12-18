"""HTML to readable Markdown, with the standard library only.

Keeps headings, paragraphs, lists, links, tables (as rows) and code. Drops scripts, styles, navigation, footers, forms
and hidden parts. When the page has a ``<main>`` or ``<article>``, only that is kept: it is where the content is.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from urllib.parse import urljoin

__all__ = ["Page", "html_to_markdown"]

_SKIP = frozenset({"script", "style", "noscript", "svg", "nav", "footer", "form", "iframe", "template", "button", "select", "aside", "header"})
_BLOCK = frozenset({"p", "div", "section", "article", "main", "blockquote", "figure", "figcaption", "table", "tr", "ul", "ol", "dl", "dd", "dt", "br", "hr"})
_VOID = frozenset({"br", "hr", "img", "input", "meta", "link", "area", "base", "col", "embed", "source", "track", "wbr"})


class Page:
    """A cleaned page."""

    __slots__ = ("description", "language", "markdown", "title")

    def __init__(self, title: str, markdown: str, description: str, language: str) -> None:
        self.title = title
        self.markdown = markdown
        self.description = description
        self.language = language


def html_to_markdown(html: str, *, base_url: str = "") -> Page:
    """Clean ``html`` into Markdown. Relative links are made absolute against ``base_url``."""
    parser = _Parser(base_url)

    try:
        parser.feed(html)
        parser.close()
    except Exception:  # noqa: BLE001, S110 - broken HTML: keep what was read so far
        pass

    main = parser.main_text()
    text = main if len(main) >= 200 else parser.all_text()

    return Page(parser.title.strip(), _tidy(text), parser.description, parser.language)


class _Parser(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.title = ""
        self.description = ""
        self.language = ""
        self._in_title = False
        self._skip = 0
        self._main_depth = 0
        self._all: list[str] = []
        self._main: list[str] = []
        self._href: list[str | None] = []
        self._list: list[str] = []
        self._ordinal: list[int] = []
        self._pre = 0

    # ------------------------------------------------------------------ output
    def _write(self, text: str) -> None:
        self._all.append(text)

        if self._main_depth:
            self._main.append(text)

    def all_text(self) -> str:
        return "".join(self._all)

    def main_text(self) -> str:
        return "".join(self._main)

    # ------------------------------------------------------------------- tags
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key: value or "" for key, value in attrs}

        if tag == "html":
            self.language = values.get("lang", "")

        if tag == "meta" and values.get("name", "").lower() == "description":
            self.description = values.get("content", "")[:500]

        if tag == "title":
            self._in_title = True
            return

        hidden = "hidden" in values or values.get("aria-hidden") == "true" or "display:none" in values.get("style", "").replace(" ", "")

        if self._skip or tag in _SKIP or hidden:
            if tag not in _VOID:
                self._skip += 1

            return

        if tag in ("main", "article"):
            self._main_depth += 1

        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._write("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in ("ul", "ol"):
            self._list.append(tag)
            self._ordinal.append(0)
            self._write("\n")
        elif tag == "li":
            indent = "  " * max(len(self._list) - 1, 0)

            if self._list and self._list[-1] == "ol":
                self._ordinal[-1] += 1
                self._write(f"\n{indent}{self._ordinal[-1]}. ")
            else:
                self._write(f"\n{indent}- ")
        elif tag == "a":
            href = values.get("href", "")
            self._href.append(urljoin(self.base_url, href) if href and not href.startswith(("javascript:", "#", "mailto:")) else None)
            self._write("[")
        elif tag == "pre":
            self._pre += 1
            self._write("\n\n```\n")
        elif tag == "code" and not self._pre:
            self._write("`")
        elif tag in ("strong", "b"):
            self._write("**")
        elif tag in ("td", "th"):
            self._write(" | ")
        elif tag == "img" and values.get("alt"):
            self._write(f" [image: {values['alt'][:120]}] ")
        elif tag in _BLOCK:
            self._write("\n\n" if tag in ("p", "div", "section", "blockquote", "table") else "\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
            return

        if self._skip:
            if tag not in _VOID:
                self._skip -= 1

            return

        if tag in ("main", "article") and self._main_depth:
            self._main_depth -= 1

        if tag in ("h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote", "table"):
            self._write("\n\n")
        elif tag in ("ul", "ol") and self._list:
            self._list.pop()
            self._ordinal.pop()
            self._write("\n")
        elif tag == "a" and self._href:
            href = self._href.pop()
            self._write(f"]({href})" if href else "]")
        elif tag == "pre" and self._pre:
            self._pre -= 1
            self._write("\n```\n\n")
        elif tag == "code" and not self._pre:
            self._write("`")
        elif tag in ("strong", "b"):
            self._write("**")
        elif tag == "tr":
            self._write(" |\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
            return

        if self._skip:
            return

        self._write(data if self._pre else re.sub(r"\s+", " ", data))


def _tidy(text: str) -> str:
    text = re.sub(r"\[\s*\]\([^)]*\)", "", text)  # links with no text
    text = re.sub(r"\[([^\]]*)\](?!\()", r"\1", text)  # "[text]" left from links without a usable address
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+(?=[^\s-]|\d)", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
