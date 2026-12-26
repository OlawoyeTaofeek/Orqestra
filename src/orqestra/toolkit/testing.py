"""Test agents that use the toolkit with no network, no key and no cost.

    search = oq.toolkit.testing.FakeSearch({"cashless policy": [SearchHit(title="CBN circular", url="https://cbn.gov.ng/x")]})
    agent = oq.Agent(llm, tools=[oq.toolkit.web_search(backend=search)])
    ...
    assert search.queries == ["cashless policy 2026"]
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager

import httpx2

from orqestra.toolkit._net import RESOLVER, TRANSPORT
from orqestra.toolkit.search import SearchHit

__all__ = ["FakeSearch", "offline", "search"]

PUBLIC_TEST_ADDRESS = "93.184.215.14"


@contextmanager
def offline(handler: Callable[[httpx2.Request], httpx2.Response], *, addresses: Mapping[str, str] | None = None) -> Iterator[None]:
    """Answer every toolkit HTTP request with ``handler`` and resolve host names without DNS.

    Host names resolve to a public test address unless ``addresses`` maps them (``{"intranet.local": "10.0.0.5"}``
    checks that private addresses are refused).

        def pages(request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(200, html="<main><p>Hello</p></main>")

        with oq.toolkit.testing.offline(pages):
            result = agent.run("Summarise https://example.com/")
    """
    mapped = {host.lower(): address for host, address in (addresses or {}).items()}
    transport_token = TRANSPORT.set(httpx2.MockTransport(handler))
    resolver_token = RESOLVER.set(lambda host: [mapped.get(host.lower(), PUBLIC_TEST_ADDRESS)])

    try:
        yield
    finally:
        TRANSPORT.reset(transport_token)
        RESOLVER.reset(resolver_token)


class FakeSearch:
    """A search backend that answers from a dictionary and records every query.

    Args:
        results: Query text (or a word in it, matched case-insensitively) to the hits to return.
        default: Hits for a query nothing matches (default: none).
        cost_per_search: Pretend price, to test budgets.
    """

    name = "fake"

    def __init__(self, results: Mapping[str, Sequence[SearchHit]] | None = None, *, default: Sequence[SearchHit] = (), cost_per_search: float = 0.0) -> None:
        self.results = {key.lower(): list(value) for key, value in (results or {}).items()}
        self.default = list(default)
        self.cost_per_search: float | None = cost_per_search
        self.queries: list[str] = []

    async def search(self, http: httpx2.AsyncClient, query: str, max_results: int) -> list[SearchHit]:
        self.queries.append(query)
        wanted = query.lower()
        hits = self.results.get(wanted) or next((hits for key, hits in self.results.items() if key in wanted), self.default)

        return [hit.model_copy(update={"source": hit.source or self.name}) for hit in hits[:max_results]]


def search(hits: Sequence[SearchHit], *, cost_per_search: float = 0.0) -> FakeSearch:
    """A fake search backend that returns ``hits`` for every query: ``web_search(backend=testing.search([...]))``."""
    return FakeSearch(default=hits, cost_per_search=cost_per_search)
