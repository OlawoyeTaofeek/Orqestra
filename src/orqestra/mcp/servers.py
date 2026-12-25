"""MCP servers as tool sources: ``oq.mcp.stdio(...)`` for a local program, ``oq.mcp.http(...)`` for a URL.

    files = oq.mcp.stdio("npx", ["-y", "@modelcontextprotocol/server-filesystem", "./docs"])
    agent = oq.Agent("openai:gpt-4o-mini", tools=[files])
    agent.run("Which files mention refunds?")       # connects on first use; agent.close() disconnects

A server's tools go through the same executor as your own: validation, guards, approvals, timeouts, events and the
side-effect rules. A tool the server marks read-only (``readOnlyHint``) is an ordinary tool; any other tool is
treated as one that changes something (the MCP default), so a call whose outcome is unknown is never repeated
blindly. Pass ``side_effects=False`` when you know a server only reads.

A server that stops while a run is using it gives the model an error result instead of crashing the run, unless the
call may already have acted (then ``ToolOutcomeUnknownError``, as for any side-effecting tool). The next run
reconnects.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.metadata
import binascii
import contextlib
import os
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, Literal, Self
from urllib.parse import urlparse

import httpx2

from orqestra.core.blocks import AudioPart, ImagePart, TextPart
from orqestra.core.errors import (
    MCPConnectionError,
    MCPError,
    MCPProtocolError,
    MCPTimeoutError,
    ToolDefinitionError,
    ToolExecutionError,
    ToolTimeoutError,
)
from orqestra.core.protocols import ToolContext
from orqestra.core.types import ToolSpec
from orqestra.mcp.client import HTTPTransport, MCPSession, StdioTransport, Transport
from orqestra.tools.decorator import ToolPolicy

__all__ = ["MCPServer", "MCPTool", "http", "stdio"]

ApproveRule = bool | Collection[str] | Callable[[str], bool]
"""Which of a server's tools need a human's approval: all (``True``), none (``False``), these names, or a test."""

_NAME_FORBIDDEN = re.compile(r"[^a-zA-Z0-9_-]")


def _tool_name(name: str, prefix: str | None) -> str:
    full = f"{prefix}_{name}" if prefix else name
    cleaned = _NAME_FORBIDDEN.sub("_", full)[:64]

    return cleaned or "tool"


class MCPTool:
    """One tool of an MCP server, usable wherever a ``Tool`` is.

    Attributes:
        server: The server it belongs to.
        remote_name: The tool's name on the server (``spec.name`` may carry a prefix).
        definition: The tool as the server described it (schema, annotations ...).
        policy: How the executor treats it (side effects, approval).
    """

    def __init__(self, server: MCPServer, definition: Mapping[str, Any], *, name: str, policy: ToolPolicy) -> None:
        self.server = server
        self.definition = dict(definition)
        self.remote_name = str(definition["name"])
        self.policy = policy
        description = definition.get("description") or definition.get("title") or (definition.get("annotations") or {}).get("title") or ""
        schema = definition.get("inputSchema") or {"type": "object", "properties": {}}

        try:
            self._spec = ToolSpec(name=name, description=str(description), parameters=_clean_schema(schema), type="function")
        except (ValueError, TypeError) as exc:
            raise MCPProtocolError(
                f"MCP server '{server.name}' describes tool '{self.remote_name}' with a schema that cannot be used: {exc}. "
                f"Leave it out with exclude=['{self.remote_name}'].",
                server=server.name,
                raw_error=exc,
            ) from exc

    @property
    def spec(self) -> ToolSpec:
        return self._spec

    @property
    def name(self) -> str:
        """The name the model sees (with the server's ``prefix``, if any)."""
        return self._spec.name

    @property
    def description(self) -> str:
        return self._spec.description

    async def invoke(self, arguments: Mapping[str, Any], context: ToolContext | None = None) -> Any:
        """Call the tool on the server.

        Raises:
            ToolExecutionError: The server reported an error, or the connection failed (its cause says whether the
                request reached the server).
            ToolTimeoutError: The server did not answer in time.
        """
        name = self._spec.name

        try:
            result = await self.server.call_tool(self.remote_name, arguments)
        except MCPTimeoutError as exc:
            raise ToolTimeoutError(f"Tool '{name}' timed out: {exc}", tool_name=name, timeout=self.server.timeout, raw_error=exc) from exc
        except MCPConnectionError as exc:  # the cause tells "never sent" from "may have been sent"
            raise ToolExecutionError(f"Tool '{name}' failed: {exc}", tool_name=name, retryable=True, raw_error=exc) from exc
        except MCPError as exc:  # the server answered: the call was refused
            raise ToolExecutionError(f"Tool '{name}' failed: {exc}", tool_name=name) from exc

        if result.get("isError"):
            raise ToolExecutionError(_text_of(result) or f"Tool '{name}' reported an error.", tool_name=name)

        return _content_of(result)

    def __repr__(self) -> str:
        return f"MCPTool({self._spec.name!r}, server={self.server.name!r})"


class MCPServer:
    """An MCP server as a source of tools for an agent. Build one with ``oq.mcp.stdio`` or ``oq.mcp.http``.

    The connection opens on first use (or ``await server.connect()``, or ``async with server:``) and stays open for
    later runs. If the event loop it was opened on is gone (separate ``asyncio.run`` calls), it reconnects. Close it
    with ``await server.aclose()`` (an ``Agent`` closes its servers in ``agent.close()``).

    Args:
        transport: How to reach it (``StdioTransport`` or ``HTTPTransport``).
        name: Used in error messages, events and as the optional tool prefix.
        prefix: Put ``<prefix>_`` before every tool name, to keep two servers' tools apart. ``True`` uses ``name``.
        only: Offer just these tools (server names).
        exclude: Never offer these tools.
        approve: Ask a human before calling: all tools (``True``), these names, or ``lambda name: ...``.
        side_effects: ``False``: every tool only reads (safe to retry, never "outcome unknown"). ``True``: every tool
            changes something. ``None`` (default): read-only exactly when the server marks it ``readOnlyHint``.
        timeout: Seconds to wait for one tool call. The tool executor's own timeout also applies.
        connect_timeout: Seconds for starting the server and the handshake.
        protocol: Which MCP revision to speak. ``"auto"`` (default) asks ``server/discover`` first (the stateless
            2026-07-28 revision) and falls back to the ``initialize`` handshake of earlier revisions; the answer is
            remembered for reconnects. ``"modern"`` or ``"legacy"`` skip the question (a legacy server that ignores
            unknown requests otherwise costs up to 10 seconds on the first connect).
    """

    def __init__(
        self,
        transport: Transport,
        *,
        name: str,
        prefix: str | bool | None = None,
        only: Collection[str] | None = None,
        exclude: Collection[str] = (),
        approve: ApproveRule = False,
        side_effects: bool | None = None,
        timeout: float = 60.0,
        connect_timeout: float = 30.0,
        protocol: Literal["auto", "modern", "legacy"] = "auto",
    ) -> None:
        if timeout <= 0 or connect_timeout <= 0:
            raise ValueError("timeout and connect_timeout must be positive.")

        if protocol not in ("auto", "modern", "legacy"):
            raise ValueError("protocol must be 'auto', 'modern' or 'legacy'.")

        self.transport = transport
        self.name = name
        self.prefix = name if prefix is True else (prefix or None)
        self.only = None if only is None else frozenset(only)
        self.exclude = frozenset(exclude)
        self.approve = approve
        self.side_effects = side_effects
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self.protocol = protocol
        self._era: Literal["auto", "modern", "legacy"] = protocol  # what the server turned out to speak
        self._session: MCPSession | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock: asyncio.Lock | None = None
        self._tools: list[MCPTool] | None = None

    # ------------------------------------------------------------ lifecycle
    @property
    def connected(self) -> bool:
        return self._session is not None and not self._session.closed

    @property
    def instructions(self) -> str | None:
        """What the server says about how to use it (from the handshake), if anything."""
        return self._session.instructions if self._session is not None else None

    @property
    def protocol_version(self) -> str | None:
        """The MCP revision agreed with the server (``None`` before connecting)."""
        return self._session.protocol_version if self._session is not None else None

    @property
    def server_info(self) -> dict[str, Any]:
        """The server's own name and version (from the handshake)."""
        return dict(self._session.server_info) if self._session is not None else {}

    async def connect(self) -> None:
        """Connect now, if not already connected on this event loop.

        Raises:
            MCPConnectionError, MCPTimeoutError, MCPAuthenticationError, MCPProtocolError: See ``MCPSession.start``.
        """
        loop = asyncio.get_running_loop()

        if self._loop is not loop:  # first use, or a new event loop: the old connection cannot be used from here
            self._abandon()
            self._loop, self._lock = loop, asyncio.Lock()

        assert self._lock is not None

        async with self._lock:
            if self.connected:
                return

            if self._session is not None:  # it broke: clean up before starting again
                with contextlib.suppress(Exception):
                    await self._session.close()

            self._tools = None
            session = MCPSession(self.transport, server=self.name, timeout=self.timeout, client_version=_client_version())

            try:
                await session.start(timeout=self.connect_timeout, era=self._era)
            except BaseException:
                with contextlib.suppress(Exception):
                    await session.close()

                raise

            self._session = session
            self._era = "modern" if session.modern else "legacy"

    def _abandon(self) -> None:
        """Forget a connection made on another event loop (a local server process is stopped)."""
        if isinstance(self.transport, StdioTransport):
            self.transport.abandon()

        self._session, self._tools = None, None

    async def aclose(self) -> None:
        """Disconnect (a local server process is stopped). Using the server again reconnects."""
        session, self._session, self._tools = self._session, None, None

        if session is not None and self._loop is asyncio.get_running_loop():
            await session.close()
        elif session is not None:
            self._abandon()

    async def __aenter__(self) -> Self:
        await self.connect()

        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # ---------------------------------------------------------------- tools
    async def get_tools(self) -> list[MCPTool]:
        """The server's tools, after ``only`` and ``exclude`` (connects if needed; listed again if they changed)."""
        await self.connect()
        session = self._session
        assert session is not None

        if self._tools is None or session.tools_changed:
            self._tools = self._build(await session.list_tools(timeout=self.connect_timeout))

        return list(self._tools)

    async def list_tools(self) -> list[dict[str, Any]]:
        """The server's tool definitions as it sent them (no filtering)."""
        await self.connect()
        assert self._session is not None

        return await self._session.list_tools(timeout=self.connect_timeout)

    async def call_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Call a tool by its server name and return the raw MCP result."""
        await self.connect()
        assert self._session is not None

        return await self._session.call_tool(name, arguments, timeout=self.timeout)

    def _build(self, definitions: Sequence[Mapping[str, Any]]) -> list[MCPTool]:
        tools: list[MCPTool] = []
        names: dict[str, str] = {}

        for definition in definitions:
            remote = definition.get("name")

            if not isinstance(remote, str) or not remote:
                continue

            if (self.only is not None and remote not in self.only) or remote in self.exclude:
                continue

            name = _tool_name(remote, self.prefix)

            if name in names:
                raise ToolDefinitionError(
                    f"MCP server '{self.name}' has two tools that become '{name}' ('{names[name]}' and '{remote}')."
                )

            names[name] = remote
            tools.append(MCPTool(self, definition, name=name, policy=self._policy(remote, definition)))

        if self.only is not None:
            missing = sorted(self.only - set(names.values()))

            if missing:
                raise ToolDefinitionError(
                    f"MCP server '{self.name}' has no tool named {', '.join(missing)}. It offers: "
                    f"{', '.join(sorted(str(d.get('name')) for d in definitions))}."
                )

        return tools

    def _policy(self, remote: str, definition: Mapping[str, Any]) -> ToolPolicy:
        hints = definition.get("annotations") or {}
        read_only = isinstance(hints, Mapping) and hints.get("readOnlyHint") is True
        side_effects = self.side_effects if self.side_effects is not None else not read_only
        idempotent = side_effects and isinstance(hints, Mapping) and hints.get("idempotentHint") is True
        rule = self.approve

        if callable(rule):
            needs_approval = bool(rule(remote))
        elif isinstance(rule, bool):
            needs_approval = rule
        else:
            needs_approval = remote in rule

        return ToolPolicy(
            side_effects=side_effects,
            idempotent=idempotent,
            needs_approval=needs_approval,
            tags=("mcp", f"mcp:{self.name}"),
        )

    def __repr__(self) -> str:
        state = "connected" if self.connected else "not connected"

        return f"MCPServer({self.name!r}, {self.transport!r}, {state})"


# ============================================================================
# FACTORIES
# ============================================================================


def stdio(
    command: str,
    args: Sequence[str] = (),
    *,
    name: str | None = None,
    env: Mapping[str, str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    inherit_env: bool = False,
    prefix: str | bool | None = None,
    only: Collection[str] | None = None,
    exclude: Collection[str] = (),
    approve: ApproveRule = False,
    side_effects: bool | None = None,
    timeout: float = 60.0,
    connect_timeout: float = 60.0,
    protocol: Literal["auto", "modern", "legacy"] = "auto",
) -> MCPServer:
    """An MCP server run as a local program.

    >>> files = oq.mcp.stdio("npx", ["-y", "@modelcontextprotocol/server-filesystem", "./docs"])
    >>> clock = oq.mcp.stdio("uvx", ["mcp-server-time"], side_effects=False)

    Args:
        command, args: The program and its arguments.
        name: Defaults to the package or script name in ``args``.
        env: Extra environment variables for the program. Your own environment is **not** passed on (only ``PATH``,
            the user's folders and proxy settings), so give the server the keys it needs here, or set ``inherit_env``.
        cwd: Working folder for the program.
        prefix, only, exclude, approve, side_effects, timeout, connect_timeout, protocol: See ``MCPServer``. The first start of a
            server fetched by ``npx`` or ``uvx`` may take a while, hence the longer ``connect_timeout``.
    """
    label = name or _name_from_command(command, args)
    transport = StdioTransport(command, args, env=env, cwd=cwd, inherit_env=inherit_env, server=label)

    return MCPServer(
        transport,
        name=label,
        prefix=prefix,
        only=only,
        exclude=exclude,
        approve=approve,
        side_effects=side_effects,
        timeout=timeout,
        connect_timeout=connect_timeout,
        protocol=protocol,
    )


def http(
    url: str,
    *,
    name: str | None = None,
    headers: Mapping[str, str] | None = None,
    client: httpx2.AsyncClient | None = None,
    prefix: str | bool | None = None,
    only: Collection[str] | None = None,
    exclude: Collection[str] = (),
    approve: ApproveRule = False,
    side_effects: bool | None = None,
    timeout: float = 60.0,
    connect_timeout: float = 30.0,
    protocol: Literal["auto", "modern", "legacy"] = "auto",
) -> MCPServer:
    """An MCP server at a URL (Streamable HTTP).

    >>> docs = oq.mcp.http("https://example.com/mcp", headers={"Authorization": f"Bearer {token}"})

    Args:
        url: The server's MCP endpoint.
        name: Defaults to the host name.
        headers: Sent with every request (a token). Never logged or shown in events.
        client: Your own ``httpx2.AsyncClient``.
        prefix, only, exclude, approve, side_effects, timeout, connect_timeout, protocol: See ``MCPServer``.
    """
    label = name or (urlparse(url).hostname or "mcp").split(".")[0]
    transport = HTTPTransport(url, headers=headers, server=label, client=client, connect_timeout=connect_timeout)

    return MCPServer(
        transport,
        name=label,
        prefix=prefix,
        only=only,
        exclude=exclude,
        approve=approve,
        side_effects=side_effects,
        timeout=timeout,
        connect_timeout=connect_timeout,
        protocol=protocol,
    )


def _client_version() -> str:
    try:
        return importlib.metadata.version("orqestra")
    except importlib.metadata.PackageNotFoundError:  # running from a source tree that was never installed
        return "0"


def _name_from_command(command: str, args: Sequence[str]) -> str:
    """``npx -y @scope/server-files@1.2`` -> ``server-files``; ``python server.py`` -> ``server``."""
    for arg in reversed(args):
        if arg.startswith("-") or os.path.isdir(arg):
            continue

        base = arg.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        base = base.split("@", 1)[0] if not base.startswith("@") else base
        base = os.path.splitext(base)[0]

        if base and not base.startswith("."):
            return _NAME_FORBIDDEN.sub("_", base)[:40]

    return _NAME_FORBIDDEN.sub("_", os.path.splitext(os.path.basename(command))[0])[:40] or "mcp"


# ============================================================================
# RESULTS
# ============================================================================


def _clean_schema(schema: Any) -> dict[str, Any]:
    """The tool's input schema as a JSON-schema object (``$schema`` removed: some providers reject it)."""
    if not isinstance(schema, Mapping):
        raise TypeError("inputSchema is not an object")

    cleaned = {key: value for key, value in schema.items() if key != "$schema"}
    cleaned.setdefault("type", "object")

    if cleaned.get("type") == "object":
        cleaned.setdefault("properties", {})

    return cleaned


def _text_of(result: Mapping[str, Any]) -> str:
    parts = result.get("content") or []

    return "\n".join(str(p.get("text", "")) for p in parts if isinstance(p, Mapping) and p.get("type") == "text").strip()


def _content_of(result: Mapping[str, Any]) -> Any:
    """What the model sees: text as a string; images and audio as parts; structured data when that is all there is."""
    parts: list[Any] = []

    for item in result.get("content") or []:
        if not isinstance(item, Mapping):
            continue

        kind = item.get("type")

        if kind == "text":
            parts.append(str(item.get("text", "")))
        elif kind in ("image", "audio"):
            media = _media_part(item)
            parts.append(media if media is not None else f"[{kind} the model cannot read: {item.get('mimeType', 'unknown type')}]")
        elif kind == "resource":
            resource = item.get("resource") or {}
            uri = resource.get("uri", "")
            text = resource.get("text")
            parts.append(f"[{uri}]\n{text}" if isinstance(text, str) else f"[binary resource {uri} ({resource.get('mimeType', 'unknown type')})]")
        elif kind == "resource_link":
            parts.append(f"[resource: {item.get('name') or item.get('uri')} {item.get('uri', '')}]".strip())

    if not parts:
        structured = result.get("structuredContent")

        return structured if structured is not None else ""

    if all(isinstance(part, str) for part in parts):
        return "\n".join(parts)

    return [TextPart(text=part) if isinstance(part, str) else part for part in parts]


def _media_part(item: Mapping[str, Any]) -> ImagePart | AudioPart | None:
    data, media_type = item.get("data"), item.get("mimeType")

    if not isinstance(data, str) or not isinstance(media_type, str):
        return None

    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        return None

    try:
        if item.get("type") == "image":
            return ImagePart.from_bytes(raw, media_type=media_type)

        return AudioPart.from_bytes(raw, media_type=media_type)
    except Exception:  # noqa: BLE001 - an unusual media type is shown as a note instead
        return None
