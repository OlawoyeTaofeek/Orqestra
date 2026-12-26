"""Fetching from the internet for toolkit tools: public addresses only, a size cap, redirects checked one by one.

A model can be talked into fetching ``http://169.254.169.254/`` (cloud credentials), ``http://localhost:8080/admin`` or a
printer on the office network. Every request here resolves the host first and refuses private, loopback, link-local,
multicast and reserved addresses, and does it again for each redirect. ``allow_private=True`` turns this off, for tools
you point at your own intranet on purpose.

Known limit: the address is checked, then connected to by name, so a DNS server that answers differently the second
time (DNS rebinding) is not stopped here. Run agents that browse in a network that cannot reach internal services.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx2

from orqestra.llm.providers._base.tls import system_trust

__all__ = ["USER_AGENT", "BlockedAddressError", "FetchError", "Fetched", "check_url", "fetch", "new_client"]

USER_AGENT = "agent-toolkit/1.0 (automated reader; python-httpx2)"
"""Says honestly that an automated reader is calling, without naming the application or anyone behind it."""


class FetchError(Exception):
    """A page could not be fetched. The message is written for the model to read."""


class BlockedAddressError(FetchError):
    """The address is not on the public internet."""


@dataclass(frozen=True, slots=True)
class Fetched:
    url: str
    status: int
    content_type: str
    body: bytes
    truncated: bool


# Set by oq.toolkit.testing.offline(): every request goes to a test handler, every host name to a fake address.
TRANSPORT: ContextVar[httpx2.AsyncBaseTransport | None] = ContextVar("orqestra_toolkit_transport", default=None)
RESOLVER: ContextVar[Callable[[str], list[str]] | None] = ContextVar("orqestra_toolkit_resolver", default=None)


def new_client(*, timeout: float = 20.0) -> httpx2.AsyncClient:
    """An HTTP client for tools: your computer's certificates, a clear user agent, redirects followed by ``fetch``."""
    transport = TRANSPORT.get()

    if transport is not None:
        return httpx2.AsyncClient(transport=transport, timeout=timeout, follow_redirects=False, headers={"User-Agent": USER_AGENT})

    return httpx2.AsyncClient(verify=system_trust(), timeout=timeout, follow_redirects=False, headers={"User-Agent": USER_AGENT})


async def check_url(url: str, *, allow_private: bool = False) -> str:
    """Return ``url`` if it is an http(s) address on the public internet.

    Raises:
        FetchError: Not http(s), or no host.
        BlockedAddressError: The host resolves to a private or special address.
    """
    parts = urlsplit(url)

    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise FetchError(f"Only http and https addresses can be fetched, not {url[:200]!r}.")

    if allow_private:
        return url

    host = parts.hostname

    resolver = RESOLVER.get()

    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        if resolver is not None:
            addresses = [ipaddress.ip_address(address) for address in resolver(host)]
            return _checked(url, host, addresses)

        try:
            infos = await asyncio.get_running_loop().getaddrinfo(host, parts.port or (443 if parts.scheme == "https" else 80), type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise FetchError(f"The host {host!r} does not exist (DNS lookup failed).") from exc

        addresses = [ipaddress.ip_address(info[4][0]) for info in infos]

    return _checked(url, host, addresses)


def _checked(url: str, host: str, addresses: list[ipaddress.IPv4Address | ipaddress.IPv6Address]) -> str:
    for address in addresses:
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped

        if not address.is_global or address.is_multicast:
            raise BlockedAddressError(f"{host} points to a private or special address ({address}); only public websites can be fetched.")

    return url


async def fetch(
    client: httpx2.AsyncClient,
    url: str,
    *,
    max_bytes: int,
    allow_private: bool = False,
    max_redirects: int = 5,
    headers: dict[str, str] | None = None,
) -> Fetched:
    """GET ``url`` (following up to ``max_redirects`` redirects, each one checked), reading at most ``max_bytes``.

    Raises:
        FetchError: Blocked, unreachable, too many redirects, or an error status (the message says which).
    """
    current = url

    for _ in range(max_redirects + 1):
        await check_url(current, allow_private=allow_private)

        try:
            async with client.stream("GET", current, headers=headers) as response:
                if response.is_redirect:
                    location = response.headers.get("location")

                    if not location:
                        raise FetchError(f"{current} redirected without saying where.")

                    current = urljoin(current, location)
                    continue

                if response.status_code >= 400:
                    raise FetchError(_status_message(current, response.status_code))

                body = bytearray()
                truncated = False

                async for chunk in response.aiter_bytes():
                    body.extend(chunk)

                    if len(body) > max_bytes:
                        del body[max_bytes:]
                        truncated = True
                        break

                return Fetched(str(response.url), response.status_code, response.headers.get("content-type", ""), bytes(body), truncated)
        except httpx2.TimeoutException as exc:
            raise FetchError(f"{current} took too long to answer.") from exc
        except httpx2.HTTPError as exc:
            raise FetchError(f"Could not reach {current}: {type(exc).__name__}.") from exc

    raise FetchError(f"{url} redirected more than {max_redirects} times.")


def _status_message(url: str, status: int) -> str:
    if status in (401, 403):
        return f"{url} refused access (HTTP {status}): it may need a login or block automated readers."

    if status == 404:
        return f"{url} does not exist (HTTP 404)."

    if status == 429:
        return f"{url} is rate limiting requests (HTTP 429). Try again later or use another source."

    return f"{url} answered with HTTP {status}."
