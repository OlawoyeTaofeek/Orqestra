"""Which certificates Orqestra trusts for HTTPS: the ones your computer trusts.

``httpx`` on its own trusts only a list shipped with Python (``certifi``). That fails with
``CERTIFICATE_VERIFY_FAILED`` wherever HTTPS is inspected by something the computer trusts but Python does not know:
an antivirus such as Avast, or a company or school network. Browsers work there because they ask the operating system,
and so does this module.

Certificates are always checked. Expired, self-signed and wrong-host certificates are refused as before.

``SSL_CERT_FILE`` and ``SSL_CERT_DIR`` still win when they are set: then only those certificates are trusted.
"""

from __future__ import annotations

import os
import ssl
import sys
from functools import lru_cache

import certifi

__all__ = ["system_trust"]


def system_trust() -> ssl.SSLContext | bool:
    """What to pass to ``httpx`` as ``verify``."""
    if os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
        return True  # httpx reads these variables itself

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
