"""A small MCP server over stdio for tests. Standard library only.

Tools: ``add`` (read-only), ``shout`` (no hints: treated as changing something), ``fail`` (reports an error),
``picture`` (returns an image), ``slow`` (waits), ``crash`` (the process dies mid-call), ``ping_me`` (the server pings
the client first), ``grow`` (adds a tool and announces the change), ``whoami`` (shows an environment variable).

Environment: ``MCP_TEST_VERSION`` overrides the protocol version it answers with.
"""

import json
import os
import sys
import threading
import time

PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

TOOLS = [
    {
        "name": "add",
        "description": "Add two whole numbers.",
        "inputSchema": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {"name": "shout", "description": "Say text loudly.", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "fail", "description": "Always fails.", "inputSchema": {"type": "object"}, "annotations": {"readOnlyHint": True}},
    {"name": "picture", "description": "A tiny picture.", "inputSchema": {"type": "object"}, "annotations": {"readOnlyHint": True}},
    {"name": "slow", "description": "Wait.", "inputSchema": {"type": "object", "properties": {"seconds": {"type": "number"}}}, "annotations": {"readOnlyHint": True}},
    {"name": "crash", "description": "Dies.", "inputSchema": {"type": "object"}},
    {"name": "ping_me", "description": "Pings the client, then answers.", "inputSchema": {"type": "object"}, "annotations": {"readOnlyHint": True}},
    {"name": "grow", "description": "Adds a tool.", "inputSchema": {"type": "object"}, "annotations": {"readOnlyHint": True}},
    {"name": "whoami", "description": "Shows SECRET_FOR_TEST.", "inputSchema": {"type": "object"}, "annotations": {"readOnlyHint": True}},
]

write_lock = threading.Lock()
waiting: dict[str, threading.Event] = {}


def send(message):
    with write_lock:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()


def text(value, **extra):
    return {"content": [{"type": "text", "text": value}], **extra}


def call(request_id, name, arguments):
    if name == "add":
        total = int(arguments["a"]) + int(arguments["b"])
        return text(str(total), structuredContent={"total": total})
    if name == "shout":
        return text(str(arguments.get("text", "")).upper() + "!")
    if name == "fail":
        return text("the warehouse is closed", isError=True)
    if name == "picture":
        return {"content": [{"type": "text", "text": "here it is"}, {"type": "image", "data": PNG, "mimeType": "image/png"}]}
    if name == "slow":
        time.sleep(float(arguments.get("seconds", 1)))
        return text("done")
    if name == "crash":
        sys.stderr.write("about to crash\n")
        sys.stderr.flush()
        os._exit(3)
    if name == "ping_me":
        event = threading.Event()
        waiting["srv-1"] = event
        send({"jsonrpc": "2.0", "id": "srv-1", "method": "ping"})
        if not event.wait(5):
            return text("no pong", isError=True)
        return text("pong received")
    if name == "grow":
        if not any(t["name"] == "late" for t in TOOLS):
            TOOLS.append({"name": "late", "description": "Added later.", "inputSchema": {"type": "object"}, "annotations": {"readOnlyHint": True}})
        send({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
        return text("grown")
    if name == "late":
        return text("late tool here")
    if name == "whoami":
        return text(os.environ.get("SECRET_FOR_TEST", "<not set>"))
    return None


def handle(message):
    method, request_id = message.get("method"), message.get("id")

    if method is None:  # an answer to our ping
        event = waiting.pop(str(request_id), None)
        if event is not None:
            event.set()
        return

    if request_id is None:  # a notification
        return

    if method == "initialize":
        version = os.environ.get("MCP_TEST_VERSION", message["params"]["protocolVersion"])
        result = {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": True}},
            "serverInfo": {"name": "test-server", "version": "1.0"},
            "instructions": "Use add for sums.",
        }
    elif method == "tools/list":
        cursor = (message.get("params") or {}).get("cursor")
        if cursor is None:  # two pages, to exercise paging
            result = {"tools": TOOLS[:3], "nextCursor": "page-2"}
        else:
            result = {"tools": TOOLS[3:]}
    elif method == "tools/call":
        params = message.get("params") or {}
        result = call(request_id, params.get("name"), params.get("arguments") or {})
        if result is None:
            send({"jsonrpc": "2.0", "id": request_id, "error": {"code": -32602, "message": f"Unknown tool: {params.get('name')}"}})
            return
    else:
        send({"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "Method not found"}})
        return

    send({"jsonrpc": "2.0", "id": request_id, "result": result})


def main():
    print("test MCP server starting (a log line on stdout that is not JSON)", flush=True)
    sys.stderr.write("test server ready\n")
    sys.stderr.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        message = json.loads(line)
        threading.Thread(target=handle, args=(message,), daemon=True).start()


if __name__ == "__main__":
    main()
