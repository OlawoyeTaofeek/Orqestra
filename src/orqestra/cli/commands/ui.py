"""``orqestra ui``: open the local trace UI over a trace store."""

from __future__ import annotations

from orqestra.core.settings import get_settings
from orqestra.ui.server import serve

__all__ = ["run_ui"]


def run_ui(db: str | None, host: str, port: int, open_browser: bool) -> int:
    path = db or get_settings().telemetry.resolved_sqlite_path()

    try:
        serve(path, host=host, port=port, open_browser=open_browser)
    except OSError as exc:
        print(f"Could not listen on {host}:{port}: {exc.strerror or exc}. Try another port: orqestra ui --port 7861")
        return 1

    return 0
