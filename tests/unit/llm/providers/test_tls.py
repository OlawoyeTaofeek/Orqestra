"""Orqestra trusts what the computer trusts, and still checks every certificate."""

from __future__ import annotations

import asyncio
import ssl
import sys
from typing import Any

import httpx
import pytest

from orqestra.llm.providers._base import http, tls


@pytest.fixture(autouse=True)
def clean(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    tls._context.cache_clear()
    yield
    tls._context.cache_clear()


def test_certificates_are_always_checked() -> None:
    context = tls.system_trust()

    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname


@pytest.mark.skipif(sys.platform not in ("win32", "darwin"), reason="only these systems keep certificates in their own store")
def test_windows_and_macos_ask_the_operating_system() -> None:
    import truststore

    assert isinstance(tls.system_trust(), truststore.SSLContext)


def test_without_truststore_it_still_checks_and_still_knows_public_certificates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "truststore", None)  # makes the import fail
    context = tls.system_trust()

    assert isinstance(context, ssl.SSLContext) and type(context) is ssl.SSLContext
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    assert len(context.get_ca_certs()) > 50


@pytest.mark.parametrize("variable", ["SSL_CERT_FILE", "SSL_CERT_DIR"])
def test_your_own_certificate_setting_wins(variable: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(variable, "C:/company/ca")

    assert tls.system_trust() is True


def test_every_provider_client_uses_it(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    real = httpx.AsyncClient

    def spy(**options: Any) -> httpx.AsyncClient:
        seen.update(options)
        return real(**options)

    monkeypatch.setattr(http.httpx, "AsyncClient", spy)

    async def build() -> None:
        http.HttpTransport("https://example.com")._client()

    asyncio.run(build())
    assert seen["verify"] is tls.system_trust()
