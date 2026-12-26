"""A tiny MCP server for example 08: the shop's stock, over stdio. Standard library only.

Real servers are usually written with an MCP server library; this one shows the protocol is just lines of JSON.
"""

import json
import sys

STOCK = {"rice": "40 bags", "beans": "12 bags", "garri": "out of stock"}
TOOL = {
    "name": "stock",
    "description": "How much of an item the shop has.",
    "inputSchema": {"type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"]},
    "annotations": {"readOnlyHint": True},
}


def answer(request_id: object, result: dict[str, object]) -> None:
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}) + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    message = json.loads(line)
    method, request_id = message.get("method"), message.get("id")

    if request_id is None:  # a notification
        continue

    if method == "initialize":
        version = message["params"]["protocolVersion"]
        answer(request_id, {"protocolVersion": version, "capabilities": {"tools": {}}, "serverInfo": {"name": "shop-stock", "version": "1"}})
    elif method == "tools/list":
        answer(request_id, {"tools": [TOOL]})
    elif method == "tools/call":
        item = str(message["params"]["arguments"].get("item", "")).lower()
        answer(request_id, {"content": [{"type": "text", "text": STOCK.get(item, "we do not sell that")}]})
    else:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "unknown method"}}) + "\n")
        sys.stdout.flush()
