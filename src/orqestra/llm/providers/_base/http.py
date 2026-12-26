# src/orqestra/llm/providers/_base/http.py
"""HTTP transport shared by provider adapters.

Wraps ``httpx2`` with the three things every adapter needs: one client per event
loop (so sync and async calls can share a provider), JSON and server-sent-event
requests, and translation of every failure into an Orqestra error with
``retryable`` / ``fallback_eligible`` already set.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from typing import Any, cast

import httpx2

from orqestra.core.errors import (
    InvalidResponseError,
    OrqestraError,
    ProviderError,
    error_from_exception,
    error_from_response,
)
from orqestra.llm.providers._base.tls import system_trust

__all__ = ["HttpTransport", "error_from_http", "parse_retry_after"]

_REQUEST_ID_HEADERS = ("x-request-id", "request-id", "x-amzn-requestid", "cf-ray")


def parse_retry_after(value: str | None) -> float | None:
    """Seconds from a ``Retry-After`` header (numeric form only; dates are ignored)."""
    if not value:
        return None

    try:
        seconds = float(value)
    except ValueError:
        return None

    return seconds if seconds >= 0 else None


def error_message_from_body(body: str) -> tuple[str, str | None]:
    """``(message, code)`` from a provider error body (OpenAI-style JSON, or plain text)."""
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return (body.strip()[:500] or "The provider returned an error with no details."), None

    error = data.get("error", data) if isinstance(data, dict) else data

    if isinstance(error, dict):
        message = error.get("message") or error.get("detail") or json.dumps(error)[:500]
        code = error.get("code") or error.get("type")

        return str(message), (str(code) if code is not None else None)

    if isinstance(error, str):
        return error, None

    return body.strip()[:500], None


def error_from_http(
    status_code: int, body: str, headers: Mapping[str, str], *, provider: str, model: str
) -> ProviderError:
    """Build the right ``ProviderError`` from a non-2xx response."""
    message, code = error_message_from_body(body)
    lowered = {key.lower(): value for key, value in headers.items()}
    request_id = next((lowered[name] for name in _REQUEST_ID_HEADERS if name in lowered), None)

    return error_from_response(
        message,
        status_code=status_code,
        code=code,
        provider=provider,
        model=model,
        request_id=request_id,
        retry_after=parse_retry_after(lowered.get("retry-after")),
    )


def _secrets_in(headers: Mapping[str, str]) -> tuple[str, ...]:
    """The credentials carried by ``headers`` (``Authorization`` without its scheme, ``x-api-key`` and the like)."""
    found = {
        value.split(" ", 1)[-1].strip()
        for name, value in headers.items()
        if any(word in name.lower() for word in ("authorization", "key", "token", "secret"))
    }

    return tuple(sorted((secret for secret in found if len(secret) >= 8), key=len, reverse=True))


class HttpTransport:
    """An ``httpx2`` wrapper bound to one base URL, with a client per running event loop.

    Args:
        base_url: Root of the API, for example ``https://api.groq.com/openai/v1``.
        headers: Sent with every request (authorization goes here).
        timeout: Default seconds for a request; a call may pass its own.
        provider: Name used in error messages.
        transport: An ``httpx2`` transport to use instead of the network (tests).
    """

    def __init__(
        self,
        base_url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = 60.0,
        provider: str = "",
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = dict(headers or {})
        self.timeout = timeout
        self.provider = provider
        self._transport = transport
        self._secrets = _secrets_in(self.headers)
        self._clients: dict[asyncio.AbstractEventLoop, httpx2.AsyncClient] = {}

    # --------------------------------------------------------------- client
    def _client(self) -> httpx2.AsyncClient:
        loop = asyncio.get_running_loop()
        client = self._clients.get(loop)

        if client is None or client.is_closed:
            client = httpx2.AsyncClient(transport=self._transport, timeout=self.timeout, verify=system_trust())
            self._clients[loop] = client

        return client

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def _headers(self, extra: Mapping[str, str] | None) -> dict[str, str]:
        return {"Content-Type": "application/json", "Accept": "application/json", **self.headers, **(extra or {})}

    def _clean(self, text: str) -> str:
        """``text`` without this transport's credentials (some servers repeat the key in their error message)."""
        for secret in self._secrets:
            text = text.replace(secret, "[REDACTED]")

        return text

    def _clean_error(self, body: dict[str, Any]) -> dict[str, Any]:
        """``body`` with credentials removed from an ``error`` it reports; answers are never touched."""
        if not self._secrets:
            return body

        if body.get("type") == "error":  # a stream event that is itself the error
            return cast("dict[str, Any]", json.loads(self._clean(json.dumps(body))))

        failed = body.get("response")
        holder = failed if isinstance(failed, dict) and failed.get("error") else body
        error = holder.get("error")

        if not error:
            return body

        cleaned = {**holder, "error": json.loads(self._clean(json.dumps(error)))}

        return cleaned if holder is body else {**body, "response": cleaned}

    def _wrap(self, exc: httpx2.HTTPError, model: str) -> OrqestraError:
        return error_from_exception(exc, provider=self.provider, model=model)

    # ------------------------------------------------------------- requests
    async def post_json(
        self,
        path: str,
        payload: Mapping[str, Any],
        *,
        model: str = "",
        timeout: float | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[dict[str, Any], Mapping[str, str]]:
        """POST JSON and return ``(body, response_headers)``.

        Raises:
            ProviderError: A non-2xx status, a network failure, or a body that is not a JSON object.
        """
        try:
            response = await self._client().post(
                self._url(path), json=payload, headers=self._headers(headers), timeout=timeout or self.timeout
            )
        except httpx2.HTTPError as exc:
            raise self._wrap(exc, model) from exc

        if response.status_code >= 400:
            raise error_from_http(
                response.status_code, self._clean(response.text), response.headers, provider=self.provider, model=model
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise InvalidResponseError(
                f"{self.provider or 'The provider'} returned a response that is not JSON: {self._clean(response.text)[:200]!r}",
                provider=self.provider,
                model=model,
                status_code=response.status_code,
                raw_error=exc,
            ) from exc

        if not isinstance(body, dict):
            raise InvalidResponseError(
                f"{self.provider or 'The provider'} returned JSON that is not an object.",
                provider=self.provider,
                model=model,
                status_code=response.status_code,
            )

        return self._clean_error(body), response.headers

    async def get_json(
        self,
        path: str,
        *,
        model: str = "",
        timeout: float | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """GET and return the JSON object.

        Raises:
            ProviderError: A non-2xx status, a network failure, or a body that is not a JSON object.
        """
        try:
            response = await self._client().get(
                self._url(path), headers=self._headers(headers), timeout=timeout or self.timeout
            )
        except httpx2.HTTPError as exc:
            raise self._wrap(exc, model) from exc

        if response.status_code >= 400:
            raise error_from_http(
                response.status_code, self._clean(response.text), response.headers, provider=self.provider, model=model
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise InvalidResponseError(
                f"{self.provider or 'The provider'} returned a response that is not JSON: {self._clean(response.text)[:200]!r}",
                provider=self.provider,
                model=model,
                status_code=response.status_code,
                raw_error=exc,
            ) from exc

        if not isinstance(body, dict):
            raise InvalidResponseError(
                f"{self.provider or 'The provider'} returned JSON that is not an object.",
                provider=self.provider,
                model=model,
                status_code=response.status_code,
            )

        return body

    async def get_json_any(self, path: str, *, model: str = "", timeout: float | None = None) -> Any:
        """GET and return the decoded JSON, an object or a list (some services list models as a bare array)."""
        try:
            response = await self._client().get(self._url(path), headers=self._headers(None), timeout=timeout or self.timeout)
        except httpx2.HTTPError as exc:
            raise self._wrap(exc, model) from exc

        if response.status_code >= 400:
            raise error_from_http(
                response.status_code, self._clean(response.text), response.headers, provider=self.provider, model=model
            )

        try:
            return response.json()
        except ValueError as exc:
            raise InvalidResponseError(
                f"{self.provider or 'The provider'} returned a response that is not JSON: {self._clean(response.text)[:200]!r}",
                provider=self.provider,
                model=model,
                status_code=response.status_code,
                raw_error=exc,
            ) from exc

    async def stream_sse(
        self,
        path: str,
        payload: Mapping[str, Any],
        *,
        model: str = "",
        timeout: float | None = None,
        headers: Mapping[str, str] | None = None,
        on_headers: Any = None,
        on_done: Any = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """POST and yield each server-sent ``data:`` JSON object until ``[DONE]``.

        ``on_headers`` (optional callable) receives the response headers once the stream opens. ``on_done`` (optional
        callable, no arguments) is called at ``[DONE]``; a connection that closes early ends the stream without it.

        Raises:
            ProviderError: The request failed before the first event.
        """
        extra = {"Accept": "text/event-stream", **(headers or {})}

        try:
            async with self._client().stream(
                "POST", self._url(path), json=payload, headers=self._headers(extra), timeout=timeout or self.timeout
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")

                    raise error_from_http(
                        response.status_code, self._clean(body), response.headers, provider=self.provider, model=model
                    )

                if on_headers is not None:
                    on_headers(response.headers)

                async for line in response.aiter_lines():
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue

                    data = line[5:].strip()

                    if data == "[DONE]":
                        if on_done is not None:
                            on_done()

                        return

                    try:
                        parsed = json.loads(data)
                    except ValueError as exc:
                        raise InvalidResponseError(
                            f"{self.provider or 'The provider'} sent a malformed stream event: {self._clean(data)[:200]!r}",
                            provider=self.provider,
                            model=model,
                            raw_error=exc,
                        ) from exc

                    if isinstance(parsed, dict):
                        yield self._clean_error(parsed)
        except httpx2.HTTPError as exc:
            raise self._wrap(exc, model) from exc

    async def aclose(self) -> None:
        """Close the client of the current event loop (clients of other loops close with their loop)."""
        loop = asyncio.get_running_loop()
        client = self._clients.pop(loop, None)

        if client is not None:
            await client.aclose()
