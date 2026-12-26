"""Model Context Protocol: use any MCP server's tools in an agent.

>>> files = oq.mcp.stdio("npx", ["-y", "@modelcontextprotocol/server-filesystem", "./docs"])
>>> remote = oq.mcp.http("https://example.com/mcp", headers={"Authorization": f"Bearer {token}"})
>>> agent = oq.Agent("openai:gpt-4o-mini", tools=[files, remote])
"""

from orqestra.mcp.client import (
    PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    HTTPTransport,
    MCPSession,
    StdioTransport,
    Transport,
)
from orqestra.mcp.servers import MCPServer, MCPTool, http, stdio

__all__ = [
    "PROTOCOL_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "HTTPTransport",
    "MCPServer",
    "MCPSession",
    "MCPTool",
    "StdioTransport",
    "Transport",
    "http",
    "stdio",
]
