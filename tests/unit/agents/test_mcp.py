"""MCP: a real stdio server process, and Streamable HTTP against an in-memory server; on their own and in an agent."""

from __future__ import annotations

import asyncio
import base64
import gc
import json
import sys
from pathlib import Path
from typing import Any

import httpx2
import pytest

import orqestra as oq
from orqestra.errors import (
    MCPAuthenticationError,
    MCPConnectionError,
    MCPProtocolError,
    ToolDefinitionError,
    ToolOutcomeUnknownError,
)
from orqestra.messages import ImagePart
from orqestra.testing import FakeClock, FakeProvider, Reply
from orqestra.tools.effects import certainly_not_done

SERVER = str(Path(__file__).resolve().parents[2] / "fakes" / "mcp_server.py")


def server(**options: Any) -> oq.mcp.MCPServer:
    return oq.mcp.stdio(sys.executable, [SERVER], **options)


def fake_llm(*replies: Any) -> tuple[oq.LLM, FakeProvider]:
    fake = FakeProvider(replies)

    return oq.LLM("fake:m", settings=oq.Settings(), providers={"fake": fake}, clock=FakeClock()), fake


async def tool(srv: oq.mcp.MCPServer, name: str) -> Any:
    return next(t for t in await srv.get_tools() if t.spec.name == name)


# ============================================================================
# STDIO
# ============================================================================


async def test_a_stdio_server_connects_and_lists_its_tools_across_pages() -> None:
    async with server() as srv:
        tools = await srv.get_tools()
        names = [t.spec.name for t in tools]
        assert [t.name for t in tools] == names and all(t.description == t.spec.description for t in tools)

        assert srv.server_info == {"name": "test-server", "version": "1.0"} and srv.instructions == "Use add for sums."
        assert names[:3] == ["add", "shout", "fail"] and "whoami" in names  # both pages
        assert srv.name == "mcp_server" and srv.connected

    assert not srv.connected


async def test_tools_follow_the_servers_hints_for_side_effects() -> None:
    async with server() as srv:
        policies = {t.spec.name: t.policy for t in await srv.get_tools()}

    assert not policies["add"].side_effects  # readOnlyHint
    assert policies["shout"].side_effects and policies["crash"].side_effects  # no hint: the MCP default is "changes things"
    assert all("mcp" in p.tags for p in policies.values())


async def test_side_effects_can_be_declared_for_the_whole_server() -> None:
    async with server(side_effects=False) as srv:
        assert not any(t.policy.side_effects for t in await srv.get_tools())


async def test_only_exclude_prefix_and_approve_shape_the_tools() -> None:
    async with server(only=["add", "shout"], prefix=True, approve=["shout"]) as srv:
        tools = {t.spec.name: t for t in await srv.get_tools()}

    assert set(tools) == {"mcp_server_add", "mcp_server_shout"}
    assert tools["mcp_server_shout"].policy.needs_approval and not tools["mcp_server_add"].policy.needs_approval
    assert tools["mcp_server_add"].remote_name == "add"

    async with server(exclude=["crash", "fail"]) as srv:
        assert {"crash", "fail"}.isdisjoint(t.spec.name for t in await srv.get_tools())

    with pytest.raises(ToolDefinitionError, match="no tool named nope"):
        async with server(only=["nope"]) as srv:
            await srv.get_tools()


async def test_a_tool_schema_is_cleaned_for_every_provider() -> None:
    async with server() as srv:
        add = await tool(srv, "add")

    assert "$schema" not in add.spec.parameters and add.spec.parameters["required"] == ["a", "b"]


async def test_results_come_back_as_text_images_or_errors() -> None:
    async with server() as srv:
        assert await (await tool(srv, "add")).invoke({"a": 2, "b": 3}) == "5"

        parts = await (await tool(srv, "picture")).invoke({})
        assert parts[0].text == "here it is" and isinstance(parts[1], ImagePart)

        with pytest.raises(oq.errors.ToolExecutionError, match="the warehouse is closed") as caught:
            await (await tool(srv, "fail")).invoke({})

        assert certainly_not_done(caught.value)  # the server answered that it failed


async def test_the_client_answers_a_servers_ping() -> None:
    async with server() as srv:
        assert await (await tool(srv, "ping_me")).invoke({}) == "pong received"


async def test_a_changed_tool_list_is_picked_up_on_the_next_run() -> None:
    async with server() as srv:
        await (await tool(srv, "grow")).invoke({})
        await asyncio.sleep(0.1)

        assert "late" in [t.spec.name for t in await srv.get_tools()]


async def test_your_environment_is_not_handed_to_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SECRET_FOR_TEST", "sk-do-not-leak")

    async with server() as srv:
        assert await (await tool(srv, "whoami")).invoke({}) == "<not set>"

    async with server(env={"SECRET_FOR_TEST": "given on purpose"}) as srv:
        assert await (await tool(srv, "whoami")).invoke({}) == "given on purpose"

    async with server(inherit_env=True) as srv:
        assert await (await tool(srv, "whoami")).invoke({}) == "sk-do-not-leak"


async def test_a_server_that_dies_mid_call_is_an_unknown_outcome_and_the_next_call_reconnects() -> None:
    async with server() as srv:
        with pytest.raises(oq.errors.ToolExecutionError, match="about to crash") as caught:
            await (await tool(srv, "crash")).invoke({})

        assert not certainly_not_done(caught.value)  # it may have acted before it died
        assert await (await tool(srv, "add")).invoke({"a": 1, "b": 1}) == "2"  # reconnected


async def test_a_slow_server_times_out() -> None:
    async with server(timeout=0.3) as srv:
        with pytest.raises(oq.errors.ToolTimeoutError):
            await (await tool(srv, "slow")).invoke({"seconds": 3})


async def test_a_server_that_cannot_start_says_so() -> None:
    srv = oq.mcp.stdio("definitely-not-a-real-program-xyz")

    with pytest.raises(MCPConnectionError, match="Could not start") as caught:
        await srv.connect()

    assert certainly_not_done(caught.value)


async def test_an_unsupported_protocol_version_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    srv = server(env={"MCP_TEST_VERSION": "1999-01-01"})

    with pytest.raises(MCPProtocolError, match="1999-01-01"):
        await srv.connect()


@pytest.mark.filterwarnings("ignore::ResourceWarning", "ignore::pytest.PytestUnraisableExceptionWarning")
def test_separate_event_loops_each_get_a_working_connection() -> None:
    # a process started on a loop that has since closed cannot be closed politely: it is stopped, and Python warns
    srv = server()

    async def add() -> Any:
        return await (await tool(srv, "add")).invoke({"a": 20, "b": 22})

    assert asyncio.run(add()) == "42"
    assert asyncio.run(add()) == "42"  # the first loop is gone; the server reconnects
    asyncio.run(srv.aclose())
    gc.collect()  # the warnings about the stopped process come now, inside this test
    gc.collect()


# ============================================================================
# IN AN AGENT
# ============================================================================


def test_an_agent_uses_an_mcp_servers_tools() -> None:
    llm, fake = fake_llm(Reply.tool("add", a=40, b=2), "The total is 42.")
    agent = oq.Agent(llm, tools=[server(only=["add"])])

    try:
        result = agent.run("What is 40 + 2?")
    finally:
        agent.close()

    assert result.output == "The total is 42." and result.executions[0].result.content == "42"
    assert [t.name for t in fake.requests[0].tools] == ["add"]


def test_a_failing_mcp_tool_gives_the_model_an_error_it_can_read() -> None:
    llm, _ = fake_llm(Reply.tool("fail"), "The warehouse is closed today.")
    agent = oq.Agent(llm, tools=[server(only=["fail"])])

    try:
        result = agent.run("check stock")
    finally:
        agent.close()

    assert result.executions[0].is_error and result.output == "The warehouse is closed today."


def test_a_server_dying_during_a_side_effecting_call_stops_the_run_instead_of_guessing() -> None:
    llm, _ = fake_llm(Reply.tool("crash"), "never")
    agent = oq.Agent(llm, tools=[server(only=["crash"])])

    try:
        with pytest.raises(ToolOutcomeUnknownError):
            agent.run("go")
    finally:
        agent.close()


def test_a_server_dying_during_a_read_only_call_is_just_an_error_result() -> None:
    llm, _ = fake_llm(Reply.tool("crash"), "It failed; I will tell the customer.")
    agent = oq.Agent(llm, tools=[server(only=["crash"], side_effects=False)])

    try:
        result = agent.run("go")
    finally:
        agent.close()

    assert result.executions[0].is_error and result.finished


def test_a_tool_name_clash_with_an_mcp_server_is_reported() -> None:
    @oq.tool
    def add(a: int, b: int) -> int:
        """Add."""
        return a + b

    agent = oq.Agent(fake_llm("x")[0], tools=[add, server(only=["add"])])

    try:
        with pytest.raises(ToolDefinitionError, match="add"):
            agent.run("go")
    finally:
        agent.close()


# ============================================================================
# STREAMABLE HTTP
# ============================================================================


class HttpServer:
    """Just enough of a Streamable HTTP MCP server for the client tests."""

    def __init__(self, *, require: str | None = None, sse: bool = True) -> None:
        self.require = require
        self.sse = sse
        self.seen: list[httpx2.Request] = []
        self.expire_next = False
        self.deleted = False

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.seen.append(request)

        if request.method == "DELETE":
            self.deleted = True
            return httpx2.Response(200)

        if self.require is not None and request.headers.get("authorization") != self.require:
            return httpx2.Response(401, text="bad token")

        message = json.loads(request.content)
        method, request_id = message.get("method"), message.get("id")

        if method != "initialize" and request.headers.get("mcp-session-id") is None:  # what older servers do (TS SDK)
            error = {"code": -32000, "message": "Bad Request: Server not initialized"}
            return httpx2.Response(400, json={"jsonrpc": "2.0", "id": None, "error": error})

        if method == "initialize":
            body = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "web", "version": "2"}}
            return httpx2.Response(200, json={"jsonrpc": "2.0", "id": request_id, "result": body}, headers={"Mcp-Session-Id": "sess-1"})

        assert request.headers.get("mcp-session-id") == "sess-1" and request.headers.get("mcp-protocol-version") == "2025-06-18"

        if self.expire_next:
            self.expire_next = False
            return httpx2.Response(404)

        if request_id is None:  # a notification or a response
            return httpx2.Response(202)

        if method == "tools/list":
            tools = [{"name": "weather", "description": "Weather in a city.", "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}}}, "annotations": {"readOnlyHint": True}}]
            result: dict[str, Any] = {"tools": tools}
        else:
            city = message["params"]["arguments"]["city"]
            result = {"content": [{"type": "text", "text": f"31C and sunny in {city}"}]}

        reply = {"jsonrpc": "2.0", "id": request_id, "result": result}

        if not self.sse:
            return httpx2.Response(200, json=reply)

        stream = f": keep-alive\n\nevent: message\ndata: {json.dumps({'jsonrpc': '2.0', 'method': 'notifications/message', 'params': {}})}\n\ndata: {json.dumps(reply)}\n\n"
        return httpx2.Response(200, text=stream, headers={"content-type": "text/event-stream"})


def http_server(fake: HttpServer, **options: Any) -> oq.mcp.MCPServer:
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(fake.handle))

    return oq.mcp.http("https://tools.example.com/mcp", client=client, **options)


@pytest.mark.parametrize("sse", [True, False], ids=["event-stream", "json"])
async def test_an_http_server_works_with_streams_and_plain_json(sse: bool) -> None:
    fake = HttpServer(sse=sse)

    async with http_server(fake) as srv:
        weather = await tool(srv, "weather")
        assert await weather.invoke({"city": "Lagos"}) == "31C and sunny in Lagos"
        assert srv.name == "tools" and srv.server_info["name"] == "web"

    assert fake.deleted  # the session was closed on the server too


async def test_an_http_server_that_refuses_the_token_says_so() -> None:
    fake = HttpServer(require="Bearer right")

    with pytest.raises(MCPAuthenticationError, match="refused the credentials"):
        await http_server(fake, headers={"Authorization": "Bearer wrong"}).connect()

    async with http_server(fake, headers={"Authorization": "Bearer right"}) as srv:
        assert await (await tool(srv, "weather")).invoke({"city": "Abuja"}) == "31C and sunny in Abuja"


async def test_an_expired_http_session_is_never_sent_and_reconnects() -> None:
    fake = HttpServer()

    async with http_server(fake) as srv:
        weather = await tool(srv, "weather")
        fake.expire_next = True

        with pytest.raises(oq.errors.ToolExecutionError, match="ended the session") as caught:
            await weather.invoke({"city": "Kano"})

        assert certainly_not_done(caught.value)


def test_the_headers_never_appear_in_the_repr() -> None:
    srv = oq.mcp.http("https://tools.example.com/mcp", headers={"Authorization": "Bearer sk-secret"})

    assert "sk-secret" not in repr(srv) and "sk-secret" not in repr(srv.transport)


# ============================================================================
# THE 2026-07-28 REVISION (stateless: server/discover, _meta on every request, no session)
# ============================================================================


async def test_a_2026_server_is_found_with_server_discover_and_used_without_a_handshake() -> None:
    async with server(env={"MCP_TEST_ERA": "modern"}) as srv:
        assert srv.protocol_version == "2026-07-28"
        assert srv.server_info == {"name": "modern-server", "version": "2.0"}
        assert srv.instructions == "Stateless now."
        assert await (await tool(srv, "add")).invoke({"a": 2, "b": 3}) == "5"
        assert srv._era == "modern"  # remembered for reconnects


async def test_an_older_server_still_gets_the_initialize_handshake() -> None:
    async with server() as srv:
        assert srv.protocol_version == "2025-06-18" and srv._era == "legacy"
        assert await (await tool(srv, "add")).invoke({"a": 1, "b": 1}) == "2"


async def test_an_older_server_that_ignores_server_discover_is_reached_after_the_probe_times_out() -> None:
    async with server(env={"MCP_TEST_ERA": "silent"}, connect_timeout=1.5) as srv:
        assert srv.protocol_version == "2025-06-18"


async def test_a_server_that_only_speaks_a_newer_revision_is_refused_by_name() -> None:
    with pytest.raises(MCPProtocolError, match="2027-03-01"):
        await server(env={"MCP_TEST_ERA": "future"}).connect()


async def test_forcing_the_older_handshake_on_a_2026_server_reports_the_servers_error() -> None:
    with pytest.raises(oq.errors.MCPError, match="-32022"):
        await server(env={"MCP_TEST_ERA": "modern"}, protocol="legacy").connect()


async def test_a_tool_that_asks_for_more_input_is_refused_clearly() -> None:
    async with server(env={"MCP_TEST_ERA": "modern"}) as srv:
        with pytest.raises(oq.errors.ToolExecutionError, match="multi round-trip"):
            await (await tool(srv, "ask")).invoke({})


def test_the_protocol_option_is_checked() -> None:
    with pytest.raises(ValueError, match="protocol"):
        server(protocol="2026")


class ModernHttpServer:
    """A 2026-07-28 server over HTTP: checks the headers mirror the body, and keeps no session."""

    def __init__(self, supported: str = "2026-07-28") -> None:
        self.supported = supported
        self.seen: list[httpx2.Request] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.seen.append(request)
        assert request.method == "POST" and "mcp-session-id" not in request.headers
        message = json.loads(request.content)
        method, request_id = message.get("method"), message.get("id")
        meta = (message.get("params") or {}).get("_meta") or {}
        version = meta.get("io.modelcontextprotocol/protocolVersion")

        def error(code: int, text: str, data: Any = None) -> httpx2.Response:
            body = {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": text, "data": data}}
            return httpx2.Response(400, json=body)

        if version != self.supported:
            return error(-32022, "Unsupported protocol version", {"supported": [self.supported]})

        if request.headers.get("mcp-protocol-version") != version or request.headers.get("mcp-method") != method:
            return error(-32020, "Header mismatch")

        if method == "server/discover":
            info = {"io.modelcontextprotocol/serverInfo": {"name": "web26", "version": "1"}}
            result: dict[str, Any] = {"resultType": "complete", "supportedVersions": [version], "capabilities": {"tools": {}}, "_meta": info}
        elif method == "tools/list":
            schema = {"type": "object", "properties": {"city": {"type": "string", "x-mcp-header": "City"}}}
            result = {"resultType": "complete", "tools": [{"name": "weather", "inputSchema": schema, "annotations": {"readOnlyHint": True}}]}
        else:
            assert request.headers["mcp-name"] == "weather"
            city = message["params"]["arguments"]["city"]
            header = request.headers["mcp-param-city"]
            assert header == city or header == "=?base64?" + base64.b64encode(city.encode()).decode() + "?="
            result = {"resultType": "complete", "content": [{"type": "text", "text": f"28C in {city}"}]}

        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": request_id, "result": result})


def modern_http(fake: ModernHttpServer, **options: Any) -> oq.mcp.MCPServer:
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(fake.handle))

    return oq.mcp.http("https://tools.example.com/mcp", client=client, **options)


async def test_a_2026_http_server_gets_its_headers_and_no_session() -> None:
    fake = ModernHttpServer()

    async with modern_http(fake) as srv:
        weather = await tool(srv, "weather")
        assert await weather.invoke({"city": "Lagos"}) == "28C in Lagos"
        assert await weather.invoke({"city": "Ìbàdàn"}) == "28C in Ìbàdàn"  # not ASCII: sent Base64-wrapped
        assert srv.protocol_version == "2026-07-28" and srv.server_info["name"] == "web26"

    assert [r.headers["mcp-method"] for r in fake.seen] == ["server/discover", "tools/list", "tools/call", "tools/call"]
    assert all(r.method == "POST" for r in fake.seen)  # no DELETE: there was no session to end


async def test_a_2026_http_server_on_a_newer_version_is_refused_by_name() -> None:
    with pytest.raises(MCPProtocolError, match="2027-03-01"):
        await modern_http(ModernHttpServer(supported="2027-03-01")).connect()
