"""Orqestra trusts what the computer trusts, and still checks every certificate."""

from __future__ import annotations

import asyncio
import ssl
import sys
from typing import Any

import httpx2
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


def test_your_own_certificate_file_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    import certifi

    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setenv("SSL_CERT_FILE", certifi.where())
    context = tls.system_trust()

    assert isinstance(context, ssl.SSLContext) and not hasattr(context, "_ctx")  # a plain context, not truststore's
    assert len(context.get_ca_certs()) > 50  # exactly the certificates in that file


def test_your_own_certificate_folder_wins(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    context = tls.system_trust()

    assert isinstance(context, ssl.SSLContext) and context.get_ca_certs() == []  # nothing else is trusted


def test_a_certificate_file_that_does_not_exist_fails_at_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing.pem"))

    with pytest.raises(FileNotFoundError):
        tls.system_trust()


def test_every_provider_client_uses_it(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    real = httpx2.AsyncClient

    def spy(**options: Any) -> httpx2.AsyncClient:
        seen.update(options)
        return real(**options)

    monkeypatch.setattr(http.httpx2, "AsyncClient", spy)

    async def build() -> None:
        http.HttpTransport("https://example.com")._client()

    asyncio.run(build())
    assert seen["verify"] is tls.system_trust()
