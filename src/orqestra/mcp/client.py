"""A small Model Context Protocol client: JSON-RPC 2.0 over stdio (a local process) or Streamable HTTP (a URL).

Only what an agent needs is here: the handshake, listing tools (with paging and change notices) and calling them.
``orqestra.mcp.servers`` turns a connected server into tools; most code uses ``oq.mcp.stdio(...)`` or
``oq.mcp.http(...)`` and never touches this module.

Failures say whether a request reached the server, so the tool executor can tell "certainly not done" from "may
have happened" for side-effecting tools:

* the server process is not running, or the connection was refused: ``MCPConnectionError`` caused by
  ``ConnectionRefusedError`` (never sent);
* the connection broke after the request was written: ``MCPConnectionError`` caused by ``ConnectionResetError``
  (may have happened);
* no answer in time: ``MCPTimeoutError`` (may have happened).

A local server is started with a reduced environment (``PATH``, the user's folders, proxy and certificate
settings): your API keys are not handed to a third-party program unless you pass them in ``env``.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import os
import shutil
import sys
import weakref
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from typing import Any

import httpx

from orqestra.core.errors import (
    MCPAuthenticationError,
    MCPConnectionError,
    MCPError,
    MCPProtocolError,
    MCPTimeoutError,
)

__all__ = [
    "PROTOCOL_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "HTTPTransport",
    "MCPSession",
    "StdioTransport",
    "Transport",
]

PROTOCOL_VERSION = "2025-06-18"
"""The protocol version this client asks for."""

SUPPORTED_PROTOCOL_VERSIONS = frozenset({"2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"})
"""Versions this client accepts when a server answers with another one."""

Message = dict[str, Any]
Deliver = Callable[[Message], Awaitable[None]]
Closed = Callable[[BaseException | None], None]

_LINE_LIMIT = 32 * 1024 * 1024  # one JSON-RPC message per line; tool results with images can be large
_METHOD_NOT_FOUND = -32601

_SAFE_ENV_WINDOWS = (
    "APPDATA", "COMSPEC", "HOMEDRIVE", "HOMEPATH", "LOCALAPPDATA", "PATH", "PATHEXT", "PROCESSOR_ARCHITECTURE",
    "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "SYSTEMDRIVE", "SYSTEMROOT", "TEMP", "TMP", "USERNAME",
    "USERPROFILE", "WINDIR",
)  # fmt: skip
_SAFE_ENV_POSIX = ("HOME", "LANG", "LC_ALL", "LOGNAME", "PATH", "SHELL", "TERM", "TMPDIR", "USER")
_NETWORK_ENV = (  # needed behind a proxy, an antivirus or a company certificate; not secrets
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS", "UV_NATIVE_TLS", "UV_SYSTEM_CERTS",
)  # fmt: skip


# ============================================================================
# TRANSPORTS
# ============================================================================


class Transport:
    """Moves JSON-RPC messages to and from one server. Subclasses: ``StdioTransport``, ``HTTPTransport``."""

    protocol_version: str | None = None

    async def open(self, deliver: Deliver, closed: Closed) -> None:
        """Start the connection. ``deliver`` receives every message from the server; ``closed`` is called once when
        the connection ends (with the error, if it broke)."""
        raise NotImplementedError

    async def send(self, message: Message) -> None:
        """Send one message. Raises ``MCPConnectionError`` (see the module notes for what its cause means)."""
        raise NotImplementedError

    async def close(self) -> None:
        raise NotImplementedError

    def diagnostics(self) -> str:
        """Extra text for an error message (the last lines a local server wrote to stderr)."""
        return ""


def _child_environment(extra: Mapping[str, str] | None, inherit: bool) -> dict[str, str]:
    if inherit:
        env = dict(os.environ)
    else:
        names = (_SAFE_ENV_WINDOWS if sys.platform == "win32" else _SAFE_ENV_POSIX) + _NETWORK_ENV
        upper = {key.upper(): key for key in os.environ}
        env = {}

        for name in names:
            key = upper.get(name.upper())

            if key is not None and not os.environ[key].startswith("()"):  # skip exported shell functions
                env[key] = os.environ[key]

    env.update(extra or {})

    return env


def _kill(process: asyncio.subprocess.Process) -> None:
    """Last resort when a server object is dropped without ``aclose()`` (or at exit)."""
    if process.returncode is None:
        with contextlib.suppress(Exception):
            process.kill()


class StdioTransport(Transport):
    """A server started as a local process; messages are lines of JSON on its stdin and stdout.

    Args:
        command: The program (``npx``, ``uvx``, ``python`` ...). Found on ``PATH``, including ``.cmd`` files on Windows.
        args: Its arguments.
        env: Extra environment variables for the process (for example the server's own API key).
        cwd: Working folder for the process.
        inherit_env: Give the process your whole environment, API keys included. Off by default.
        server: The server's name, for error messages.
    """

    def __init__(
        self,
        command: str,
        args: Sequence[str] = (),
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        inherit_env: bool = False,
        server: str = "mcp",
    ) -> None:
        self.command = command
        self.args = list(args)
        self.env = dict(env or {})
        self.cwd = cwd
        self.inherit_env = inherit_env
        self.server = server
        self._process: asyncio.subprocess.Process | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._stderr: deque[str] = deque(maxlen=20)
        self._write_lock = asyncio.Lock()
        self._finalizer: weakref.finalize[Any, Any] | None = None

    async def open(self, deliver: Deliver, closed: Closed) -> None:
        executable = shutil.which(self.command) or self.command

        try:
            self._process = await asyncio.create_subprocess_exec(
                executable,
                *self.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=_child_environment(self.env, self.inherit_env),
                cwd=self.cwd,
                limit=_LINE_LIMIT,
            )
        except (OSError, ValueError) as exc:
            raise MCPConnectionError(
                f"Could not start MCP server '{self.server}' ({self.command}): {exc}",
                server=self.server,
                raw_error=ConnectionRefusedError(str(exc)),
            ) from exc

        self._finalizer = weakref.finalize(self, _kill, self._process)
        self._tasks = [
            asyncio.create_task(self._read(deliver, closed)),
            asyncio.create_task(self._read_stderr()),
        ]

    async def _read(self, deliver: Deliver, closed: Closed) -> None:
        process = self._process
        assert process is not None and process.stdout is not None
        error: BaseException | None = None

        try:
            while True:
                line = await process.stdout.readline()

                if not line:
                    break

                text = line.strip()

                if not text:
                    continue

                try:
                    message = json.loads(text)
                except ValueError:  # some servers print logs to stdout; they are not protocol messages
                    self._stderr.append(text.decode("utf-8", "replace")[:300])
                    continue

                for item in message if isinstance(message, list) else [message]:
                    if isinstance(item, dict):
                        await deliver(item)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a broken stream ends the connection; the reason is kept
            error = exc
        finally:
            closed(error)

    async def _read_stderr(self) -> None:
        process = self._process
        assert process is not None and process.stderr is not None

        with contextlib.suppress(Exception):
            while line := await process.stderr.readline():
                text = line.decode("utf-8", "replace").rstrip()

                if text:
                    self._stderr.append(text[:300])

    async def send(self, message: Message) -> None:
        process = self._process

        if process is None or process.returncode is not None or process.stdin is None or process.stdin.is_closing():
            raise MCPConnectionError(
                f"MCP server '{self.server}' is not running.{self.diagnostics()}",
                server=self.server,
                raw_error=ConnectionRefusedError("the server process is not running"),
            )

        data = (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")

        async with self._write_lock:
            try:
                process.stdin.write(data)
                await process.stdin.drain()
            except (ConnectionError, RuntimeError) as exc:
                raise MCPConnectionError(
                    f"Lost MCP server '{self.server}' while sending to it.{self.diagnostics()}",
                    server=self.server,
                    raw_error=ConnectionResetError(str(exc)),
                ) from exc

    async def close(self) -> None:
        process = self._process

        if process is None:
            return

        if process.stdin is not None:
            with contextlib.suppress(Exception):
                process.stdin.close()

        try:  # a stdio server exits when its input closes; give it a moment, then insist
            await asyncio.wait_for(process.wait(), 2.0)
        except (TimeoutError, OSError, RuntimeError):
            with contextlib.suppress(OSError, RuntimeError, ProcessLookupError):
                process.terminate()

            try:
                await asyncio.wait_for(process.wait(), 2.0)
            except (TimeoutError, OSError, RuntimeError):
                _kill(process)

        for task in self._tasks:
            task.cancel()

        for task in self._tasks:
            with contextlib.suppress(BaseException):
                await task

        if self._finalizer is not None:
            self._finalizer.detach()

        self._process = None

    def abandon(self) -> None:
        """Stop the process without the event loop it was started on (that loop is gone)."""
        if self._process is not None:
            _kill(self._process)

        if self._finalizer is not None:
            self._finalizer.detach()

        self._process, self._finalizer, self._tasks = None, None, []

    def diagnostics(self) -> str:
        lines = [line for line in self._stderr if line.strip()][-3:]

        return (" The server wrote: " + " | ".join(lines)) if lines else ""

    def __repr__(self) -> str:
        return f"StdioTransport({self.command!r}, args={self.args!r})"


class HTTPTransport(Transport):
    """A server at a URL, using Streamable HTTP: each message is a POST; the answer is JSON or a stream of events.

    Args:
        url: The server's MCP endpoint (often ending in ``/mcp``).
        headers: Sent with every request (for example ``{"Authorization": f"Bearer {token}"}``). Never logged.
        server: The server's name, for error messages.
        client: Your own ``httpx.AsyncClient`` (proxies, certificates). It is not closed for you.
        connect_timeout: Seconds to connect.
    """

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        server: str = "mcp",
        client: httpx.AsyncClient | None = None,
        connect_timeout: float = 15.0,
    ) -> None:
        self.url = url
        self.headers = dict(headers or {})
        self.server = server
        self._client = client
        self._owns_client = client is None
        self._connect_timeout = connect_timeout
        self._deliver: Deliver | None = None
        self._closed: Closed | None = None
        self.session_id: str | None = None

    async def open(self, deliver: Deliver, closed: Closed) -> None:
        self._deliver, self._closed = deliver, closed

        if self._client is None:
            from orqestra.llm.providers._base.tls import system_trust  # the same trust store as the model providers

            timeout = httpx.Timeout(connect=self._connect_timeout, read=None, write=30.0, pool=self._connect_timeout)
            self._client = httpx.AsyncClient(timeout=timeout, verify=system_trust(), follow_redirects=True)

    def _request_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", **self.headers}

        if self.session_id is not None:
            headers["Mcp-Session-Id"] = self.session_id

        if self.protocol_version is not None:
            headers["MCP-Protocol-Version"] = self.protocol_version

        return headers

    async def send(self, message: Message) -> None:
        client, deliver = self._client, self._deliver

        if client is None or deliver is None:
            raise MCPConnectionError(
                f"MCP server '{self.server}' is not connected.", server=self.server, raw_error=ConnectionRefusedError("not connected")
            )

        body = json.dumps(message, ensure_ascii=False, separators=(",", ":"))

        try:
            async with client.stream("POST", self.url, content=body, headers=self._request_headers()) as response:
                if message.get("method") == "initialize" and response.headers.get("mcp-session-id"):
                    self.session_id = response.headers["mcp-session-id"]

                await self._check_status(response)

                if response.status_code == 202:
                    return

                if "text/event-stream" in response.headers.get("content-type", ""):
                    async for item in _server_sent_messages(response):
                        await deliver(item)
                else:
                    raw = await response.aread()

                    for item in _parse_json_body(raw, self.server):
                        await deliver(item)
        except MCPError:
            raise
        except httpx.HTTPError as exc:  # ConnectError: never sent; ReadError, RemoteProtocolError: may have been
            raise MCPConnectionError(f"MCP server '{self.server}' at {self.url}: {exc}", server=self.server, raw_error=exc) from exc

    async def _check_status(self, response: httpx.Response) -> None:
        status = response.status_code

        if status < 400:
            return

        detail = (await response.aread())[:300].decode("utf-8", "replace").strip()
        error = httpx.HTTPStatusError(f"HTTP {status}", request=response.request, response=response)

        if status in (401, 403):
            raise MCPAuthenticationError(
                f"MCP server '{self.server}' refused the credentials (HTTP {status}). Check the headers you gave it.",
                server=self.server,
                raw_error=error,
            )

        if status == 404 and self.session_id is not None:  # the server forgot the session: connect again
            self.session_id = None
            raise MCPConnectionError(
                f"MCP server '{self.server}' ended the session; it will reconnect on the next run.",
                server=self.server,
                raw_error=ConnectionRefusedError("session expired"),
            )

        raise MCPError(f"MCP server '{self.server}' answered HTTP {status}: {detail}", server=self.server, raw_error=error)

    async def close(self) -> None:
        client = self._client

        if client is not None and self.session_id is not None:  # tell the server it can forget the session
            with contextlib.suppress(Exception):
                await client.delete(self.url, headers=self._request_headers(), timeout=5.0)

        self.session_id = None

        if client is not None and self._owns_client:
            await client.aclose()
            self._client = None

        if self._closed is not None:
            self._closed(None)

    def __repr__(self) -> str:
        return f"HTTPTransport({self.url!r})"  # never the headers: they may hold a token


async def _server_sent_messages(response: httpx.Response) -> AsyncIterator[Message]:
    """The JSON-RPC messages in a ``text/event-stream`` body."""
    data: list[str] = []
    event = "message"

    async for line in response.aiter_lines():
        if line == "":
            if data and event == "message":
                text = "\n".join(data)

                with contextlib.suppress(ValueError):
                    parsed = json.loads(text)

                    for item in parsed if isinstance(parsed, list) else [parsed]:
                        if isinstance(item, dict):
                            yield item

            data, event = [], "message"
            continue

        if line.startswith(":"):
            continue

        field, _, value = line.partition(":")
        value = value.removeprefix(" ")

        if field == "data":
            data.append(value)
        elif field == "event":
            event = value or "message"

    if data and event == "message":  # a stream that ended without the final blank line
        with contextlib.suppress(ValueError):
            parsed = json.loads("\n".join(data))

            for item in parsed if isinstance(parsed, list) else [parsed]:
                if isinstance(item, dict):
                    yield item


def _parse_json_body(raw: bytes, server: str) -> list[Message]:
    if not raw.strip():
        return []

    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise MCPProtocolError(f"MCP server '{server}' sent a body that is not JSON.", server=server, raw_error=exc) from exc

    return [item for item in (parsed if isinstance(parsed, list) else [parsed]) if isinstance(item, dict)]


# ============================================================================
# SESSION
# ============================================================================


class MCPSession:
    """One connection to one server: the handshake, then requests matched to their answers.

    Many requests may be in flight at once. Requests the server sends back (``ping``) are answered; requests for
    features this client does not offer (sampling, elicitation) get a "method not found" error.

    Args:
        transport: How to reach the server.
        server: Its name, for error messages.
        timeout: Default seconds to wait for an answer.
        client_name, client_version: How this client introduces itself.
    """

    def __init__(
        self,
        transport: Transport,
        *,
        server: str = "mcp",
        timeout: float = 60.0,
        client_name: str = "orqestra",
        client_version: str = "0",
    ) -> None:
        self.transport = transport
        self.server = server
        self.timeout = timeout
        self.client_info = {"name": client_name, "version": client_version}
        self.server_info: dict[str, Any] = {}
        self.capabilities: dict[str, Any] = {}
        self.instructions: str | None = None
        self.protocol_version: str | None = None
        self.tools_changed = False
        self._ids = itertools.count(1)
        self._pending: dict[int | str, asyncio.Future[Any]] = {}
        self._background: set[asyncio.Task[Any]] = set()
        self._closed = False
        self._close_error: BaseException | None = None

    @property
    def closed(self) -> bool:
        return self._closed

    # ------------------------------------------------------------ lifecycle
    async def start(self, *, timeout: float | None = None) -> None:
        """Open the transport and do the handshake.

        Raises:
            MCPConnectionError, MCPTimeoutError, MCPAuthenticationError: The server cannot be reached.
            MCPProtocolError: It speaks a protocol version this client does not support.
        """
        await self.transport.open(self._on_message, self._on_closed)

        result = await self.request(
            "initialize",
            {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": self.client_info},
            timeout=timeout,
        )
        version = result.get("protocolVersion")

        if version not in SUPPORTED_PROTOCOL_VERSIONS:
            raise MCPProtocolError(
                f"MCP server '{self.server}' speaks protocol version {version!r}; this client supports "
                f"{', '.join(sorted(SUPPORTED_PROTOCOL_VERSIONS))}.",
                server=self.server,
            )

        self.protocol_version = self.transport.protocol_version = version
        self.server_info = dict(result.get("serverInfo") or {})
        self.capabilities = dict(result.get("capabilities") or {})
        instructions = result.get("instructions")
        self.instructions = instructions if isinstance(instructions, str) and instructions.strip() else None

        await self.notify("notifications/initialized")

    async def close(self) -> None:
        for task in list(self._background):
            task.cancel()

        await self.transport.close()
        self._on_closed(None)

    # ------------------------------------------------------------- messages
    async def request(self, method: str, params: Mapping[str, Any] | None = None, *, timeout: float | None = None) -> dict[str, Any]:
        """Send a request and return its ``result``.

        Raises:
            MCPConnectionError: Not connected, or the connection broke (see the module notes).
            MCPTimeoutError: No answer within ``timeout`` (default: the session's).
            MCPError: The server answered with an error.
        """
        if self._closed:
            raise MCPConnectionError(
                f"The connection to MCP server '{self.server}' is closed.",
                server=self.server,
                raw_error=ConnectionRefusedError("connection closed"),
            )

        request_id = next(self._ids)
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        message: Message = {"jsonrpc": "2.0", "id": request_id, "method": method}

        if params is not None:
            message["params"] = dict(params)

        limit = self.timeout if timeout is None else timeout

        try:
            result = await asyncio.wait_for(self._send_and_wait(message, future), limit)
        except TimeoutError:
            self._cancel_remote(request_id, "timed out")

            raise MCPTimeoutError(
                f"MCP server '{self.server}' did not answer '{method}' within {limit:g} seconds.{self.transport.diagnostics()}",
                server=self.server,
                raw_error=TimeoutError(method),
            ) from None
        except asyncio.CancelledError:
            self._cancel_remote(request_id, "cancelled by the client")

            raise
        finally:
            self._pending.pop(request_id, None)

        return result if isinstance(result, dict) else {}

    async def _send_and_wait(self, message: Message, future: asyncio.Future[Any]) -> Any:
        await self.transport.send(message)

        return await future

    async def notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        message: Message = {"jsonrpc": "2.0", "method": method}

        if params is not None:
            message["params"] = dict(params)

        await self.transport.send(message)

    def _cancel_remote(self, request_id: int, reason: str) -> None:
        if self._closed:
            return

        self._spawn(lambda: self.notify("notifications/cancelled", {"requestId": request_id, "reason": reason}))

    def _spawn(self, work: Callable[[], Awaitable[Any]]) -> None:
        """Run ``work()`` in the background; it is only created once it runs, so a cancelled task leaves nothing behind."""

        async def run() -> None:
            with contextlib.suppress(Exception):
                await work()

        task = asyncio.ensure_future(run())
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _on_message(self, message: Message) -> None:
        method = message.get("method")

        if method is None:  # an answer to one of our requests
            future = self._pending.get(message.get("id"))  # type: ignore[arg-type]

            if future is None or future.done():
                return

            if "error" in message:
                error = message.get("error") or {}
                text = error.get("message", "unknown error") if isinstance(error, dict) else str(error)
                code = error.get("code") if isinstance(error, dict) else None
                future.set_exception(MCPError(f"MCP server '{self.server}': {text} (code {code})", server=self.server, raw_error=error))
            else:
                future.set_result(message.get("result"))

            return

        if "id" in message:  # the server asks us something
            if method == "ping":
                reply: Message = {"jsonrpc": "2.0", "id": message["id"], "result": {}}
            else:
                reply = {
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "error": {"code": _METHOD_NOT_FOUND, "message": f"This client does not support '{method}'."},
                }

            self._spawn(lambda: self.transport.send(reply))

            return

        if method == "notifications/tools/list_changed":
            self.tools_changed = True

    def _on_closed(self, error: BaseException | None) -> None:
        if self._closed:
            return

        self._closed = True
        self._close_error = error

        for future in self._pending.values():
            if not future.done():
                future.set_exception(
                    MCPConnectionError(
                        f"Lost MCP server '{self.server}' while waiting for its answer.{self.transport.diagnostics()}",
                        server=self.server,
                        raw_error=ConnectionResetError(str(error) if error else "the server closed the connection"),
                    )
                )

    # ---------------------------------------------------------------- tools
    async def list_tools(self, *, timeout: float | None = None) -> list[dict[str, Any]]:
        """Every tool the server offers (all pages)."""
        tools: list[dict[str, Any]] = []
        cursor: str | None = None

        for _ in range(1000):
            result = await self.request("tools/list", {"cursor": cursor} if cursor else None, timeout=timeout)
            page = result.get("tools") or []

            if not isinstance(page, list):
                raise MCPProtocolError(f"MCP server '{self.server}' sent a tools list that is not a list.", server=self.server)

            tools.extend(item for item in page if isinstance(item, dict))
            cursor = result.get("nextCursor")

            if not cursor:
                break

        self.tools_changed = False

        return tools

    async def call_tool(self, name: str, arguments: Mapping[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        """Call one tool; returns the raw result (``content``, ``structuredContent``, ``isError``)."""
        return await self.request("tools/call", {"name": name, "arguments": dict(arguments)}, timeout=timeout)

    def __repr__(self) -> str:
        state = "closed" if self._closed else "open"

        return f"MCPSession({self.server!r}, {state}, protocol={self.protocol_version})"
