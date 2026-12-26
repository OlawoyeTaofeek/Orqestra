"""Which certificates Orqestra trusts for HTTPS: the ones your computer trusts.

A list shipped with Python (``certifi``) is not enough: it fails with ``CERTIFICATE_VERIFY_FAILED`` wherever HTTPS is inspected by something the computer trusts but Python does not know:
an antivirus such as Avast, or a company or school network. Browsers work there because they ask the operating system,
and so does this module.

Certificates are always checked. Expired, self-signed and wrong-host certificates are refused as before.

``SSL_CERT_FILE`` and ``SSL_CERT_DIR`` still win when they are set: then only those certificates are trusted.

``httpx2`` also uses the operating system's certificates by default. Orqestra still builds the context itself, so the
rules above hold whatever the HTTP library's defaults are, including the fallback for small containers.
"""

from __future__ import annotations

import os
import ssl
import sys
from functools import lru_cache

import certifi

__all__ = ["system_trust"]


def system_trust() -> ssl.SSLContext | bool:
    """What to pass to ``httpx2`` as ``verify``."""
    cafile, capath = os.environ.get("SSL_CERT_FILE") or None, os.environ.get("SSL_CERT_DIR") or None

    if cafile or capath:  # only the certificates named there, read here rather than left to the library's defaults
        return ssl.create_default_context(cafile=cafile, capath=capath)

    return _context()


@lru_cache(maxsize=1)  # building one can take a second on Windows, and it is safe to share
def _context() -> ssl.SSLContext:
    if sys.platform in ("win32", "darwin"):
        try:
            import truststore
        except ImportError:  # it is a dependency on these systems; the fallback below still reads the Windows store
            pass
        else:
            return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

    context = ssl.create_default_context()  # the system's certificates
    context.load_verify_locations(certifi.where())  # and Python's list, for small containers that have none

    return context
