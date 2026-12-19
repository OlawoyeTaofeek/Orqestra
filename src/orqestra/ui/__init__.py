"""The local trace UI: browse projects, traces, sessions, cost and scores in a browser. Offline, no account.

    orqestra ui --db traces.db           # then open http://127.0.0.1:7860

    >>> from orqestra.ui import TraceServer
    >>> server = TraceServer("traces.db", port=0).start()   # in a notebook; server.url, server.stop()
"""

from orqestra.ui.server import TraceServer, serve

__all__ = ["TraceServer", "serve"]
