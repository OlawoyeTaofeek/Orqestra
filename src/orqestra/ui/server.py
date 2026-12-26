"""The local trace UI: one page and a small JSON API over the trace store. Standard library only, offline.

    orqestra ui                          # http://127.0.0.1:7860, the store from llm.yml / the environment
    orqestra ui --db traces.db --port 8000

API (JSON):

* ``GET /api/health``: the store it reads, and a version that changes when anything is written
* ``GET /api/projects``
* ``GET /api/traces?project=&session=&status=&q=&limit=&offset=``
* ``GET /api/traces/<id>``: spans, timeline and scores
* ``GET /api/sessions?project=`` and ``GET /api/stats?project=``
* ``POST /api/traces/<id>/scores`` with ``{"name": ..., "value": ..., "comment": ...}``

Traces hold prompts and replies, so the server listens on 127.0.0.1 unless told otherwise. It answers only requests
addressed to the host it serves (no DNS rebinding) and takes writes only from its own page.
"""

from __future__ import annotations

import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from orqestra.observability.exporters.sqlite import SQLiteTraceStore
from orqestra.ui.views import project_view, session_views, stats_view, trace_row, trace_view

__all__ = ["TraceServer", "serve"]

_MAX_BODY = 64 * 1024
_LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}


class TraceServer:
    """The trace UI over ``store``, served on ``host:port``. ``port=0`` picks a free port (see ``url``)."""

    def __init__(self, store: SQLiteTraceStore | str | Path, *, host: str = "127.0.0.1", port: int = 7860) -> None:
        self.store = store if isinstance(store, SQLiteTraceStore) else SQLiteTraceStore(store)
        self.page = resources.files("orqestra.ui").joinpath("static/index.html").read_bytes()
        handler = type("Handler", (_Handler,), {"app": self})
        self.httpd = ThreadingHTTPServer((host, port), handler)
        self.httpd.daemon_threads = True
        self.host = host
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self.httpd.server_address[1])

    @property
    def url(self) -> str:
        shown = "127.0.0.1" if self.host in ("0.0.0.0", "") else self.host
        return f"http://{shown}:{self.port}"

    def allowed_hosts(self) -> set[str]:
        names = {self.host, *(_LOOPBACK if self.host in _LOOPBACK or self.host in ("0.0.0.0", "") else ())}
        return {f"{name}:{self.port}" for name in names} | names

    def serve_forever(self) -> None:
        self.httpd.serve_forever(poll_interval=0.25)

    def start(self) -> TraceServer:
        """Serve in a background thread (for tests and notebooks); ``stop()`` ends it."""
        self._thread = threading.Thread(target=self.serve_forever, name="orqestra-ui", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

        if self._thread is not None:
            self._thread.join(timeout=5)

    # ---------------------------------------------------------------- routes

    def get(self, path: str, query: dict[str, str]) -> Any:
        project = query.get("project") or None

        match [part for part in path.split("/") if part]:
            case ["api", "health"]:
                return {"ok": True, "store": str(self.store.path), "version": self.store.version()}
            case ["api", "projects"]:
                return [project_view(found) for found in self.store.projects()]
            case ["api", "traces"]:
                limit, offset = _bounded(query.get("limit"), 100, 1, 1000), _bounded(query.get("offset"), 0, 0, 10**9)
                found = self.store.traces(limit, offset=offset, project=project, session_id=query.get("session") or None,
                                          status=query.get("status") or None, search=query.get("q") or None)
                return [trace_row(summary) for summary in found]
            case ["api", "traces", trace_id]:
                return trace_view(self.store, unquote(trace_id))
            case ["api", "sessions"]:
                return session_views(self.store, project=project)
            case ["api", "stats"]:
                return stats_view(self.store, project=project)
            case _:
                raise LookupError(path)

    def post(self, path: str, body: dict[str, Any]) -> Any:
        match [part for part in path.split("/") if part]:
            case ["api", "traces", trace_id, "scores"]:
                name, value = body.get("name"), body.get("value")

                if not isinstance(name, str) or not isinstance(value, bool | int | float | str) or isinstance(value, str) and len(value) > 200:
                    raise ValueError("A score needs a name (text) and a value (true/false, a number, or a short label).")

                comment = body.get("comment")
                score = self.store.add_score(unquote(trace_id), name[:100], value, span_id=body.get("span_id") or None,
                                             source="human", comment=comment[:2000] if isinstance(comment, str) and comment else None)
                return score.model_dump(mode="json")
            case _:
                raise LookupError(path)


class _Handler(BaseHTTPRequestHandler):
    app: TraceServer
    server_version = "orqestra-ui"
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        if not self._host_ok():
            return

        url = urlparse(self.path)

        if url.path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, self.app.page, "text/html; charset=utf-8")
            return

        query = {key: values[-1] for key, values in parse_qs(url.query).items()}
        self._answer(lambda: self.app.get(url.path, query))

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1

        if length < 0 or length > _MAX_BODY:
            self.close_connection = True
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": f"Send a body of at most {_MAX_BODY} bytes."})
            return

        raw = self.rfile.read(length) if length else b""  # read first: refusing mid-upload resets the connection

        if not self._host_ok():
            return

        origin = self.headers.get("Origin")

        if origin is not None and urlparse(origin).netloc not in self.app.allowed_hosts():
            self._json(HTTPStatus.FORBIDDEN, {"error": "Writes are taken only from the trace UI's own page."})
            return

        if "application/json" not in (self.headers.get("Content-Type") or ""):
            self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Send JSON (Content-Type: application/json)."})
            return

        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "The body is not valid JSON."})
            return

        if not isinstance(body, dict):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Send a JSON object."})
            return

        self._answer(lambda: self.app.post(urlparse(self.path).path, body), created=True)

    def _answer(self, work: Any, *, created: bool = False) -> None:
        try:
            result = work()
        except LookupError as exc:  # KeyError (unknown trace) is a LookupError too
            message = exc.args[0] if isinstance(exc, KeyError) and exc.args else "Not found."
            self._json(HTTPStatus.NOT_FOUND, {"error": str(message)})
        except ValueError as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        else:
            self._json(HTTPStatus.CREATED if created else HTTPStatus.OK, result)

    def _host_ok(self) -> bool:
        if (self.headers.get("Host") or "") in self.app.allowed_hosts():
            return True

        self._json(HTTPStatus.MISDIRECTED_REQUEST, {"error": "Unknown host."})
        return False

    def _json(self, status: HTTPStatus, value: Any) -> None:
        self._send(status, json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"), "application/json; charset=utf-8")

    def _send(self, status: HTTPStatus, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)


def _bounded(value: str | None, default: int, low: int, high: int) -> int:
    try:
        number = int(value) if value is not None else default
    except ValueError:
        return default

    return min(max(number, low), high)


def serve(store: SQLiteTraceStore | str | Path, *, host: str = "127.0.0.1", port: int = 7860, open_browser: bool = False) -> None:
    """Serve the trace UI until interrupted (Ctrl+C)."""
    server = TraceServer(store, host=host, port=port)
    print(f"Orqestra traces: {server.url}  (store: {server.store.path})  Ctrl+C to stop.")

    if host not in _LOOPBACK:
        print("Warning: listening beyond this machine. Traces hold prompts and replies; anyone who can reach this port can read them.")

    if open_browser:
        webbrowser.open(server.url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.httpd.server_close()
