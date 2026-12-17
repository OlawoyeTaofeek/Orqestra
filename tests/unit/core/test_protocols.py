"""Tests for orqestra.core.protocols."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import pytest

from orqestra.core.errors import ConfigurationError
from orqestra.core.events import Event, StreamEnd, StreamStart, TextDelta
from orqestra.core.protocols import (
    ApprovalDecision,
    ApprovalHandler,
    AsyncCloseable,
    ChatProvider,
    Clock,
    EmbeddingProvider,
    EventSink,
    Guardrail,
    GuardrailResult,
    Provider,
    ResponseCache,
    StreamingProvider,
    Tool,
    ToolContext,
    VectorMatch,
    VectorRecord,
    VectorStore,
    ensure_implements,
    missing_members,
)
from orqestra.core.types import (
    ChatRequest,
    ChatResponse,
    EmbeddingRequest,
    EmbeddingResponse,
    ModelCapabilities,
    ToolSpec,
)


class FakeProvider:
    name = "fake"

    async def chat(self, request: ChatRequest) -> ChatResponse:
        return ChatResponse(model=request.model or "m", provider=self.name, message="hi")

    async def stream(self, request: ChatRequest) -> AsyncIterator[Any]:
        yield StreamStart(model="m", provider=self.name)
        yield TextDelta(text="hi")
        yield StreamEnd()

    def capabilities(self, model: str) -> ModelCapabilities:
        return ModelCapabilities.unverified()

    async def aclose(self) -> None:
        return None


class ChatOnly:
    name = "chat-only"

    async def chat(self, request: ChatRequest) -> ChatResponse:
        return ChatResponse(model="m", provider=self.name, message="x")


class TestProviders:
    def test_full_provider(self) -> None:
        provider: Provider = FakeProvider()
        assert isinstance(provider, Provider)
        assert isinstance(provider, ChatProvider) and isinstance(provider, StreamingProvider)
        assert isinstance(provider, AsyncCloseable)

    def test_partial_provider(self) -> None:
        assert isinstance(ChatOnly(), ChatProvider)
        assert not isinstance(ChatOnly(), Provider)
        assert not isinstance(ChatOnly(), StreamingProvider)

    def test_embedding_provider_is_separate(self) -> None:
        class Embedder:
            name = "e"

            async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
                raise NotImplementedError

        assert isinstance(Embedder(), EmbeddingProvider)
        assert not isinstance(FakeProvider(), EmbeddingProvider)

    @pytest.mark.asyncio
    async def test_fake_provider_works_through_protocol(self) -> None:
        provider: Provider = FakeProvider()
        response = await provider.chat(ChatRequest(messages="hi"))
        events = [e async for e in provider.stream(ChatRequest(messages="hi"))]
        assert response.text == "hi" and [e.type for e in events] == ["stream.start", "text.delta", "stream.end"]


class TestOtherProtocols:
    def test_tool(self) -> None:
        class Echo:
            @property
            def spec(self) -> ToolSpec:
                return ToolSpec(name="echo", description="Echo")

            async def invoke(self, arguments: Mapping[str, Any], context: ToolContext | None = None) -> Any:
                return dict(arguments)

        assert isinstance(Echo(), Tool)
        assert not isinstance(object(), Tool)

    def test_event_sink_and_clock_and_cache(self) -> None:
        class Sink:
            async def write(self, events: Sequence[Event]) -> None: ...
            async def flush(self) -> None: ...
            async def close(self) -> None: ...

        class SysClock:
            def now(self) -> datetime:
                return datetime.now(UTC)

            def monotonic(self) -> float:
                return 0.0

            async def sleep(self, seconds: float) -> None: ...

        class Cache:
            async def get(self, key: str) -> ChatResponse | None:
                return None

            async def set(self, key: str, response: ChatResponse, *, ttl_seconds: float | None = None) -> None: ...
            async def delete(self, key: str) -> None: ...

        assert isinstance(Sink(), EventSink)
        assert isinstance(SysClock(), Clock)
        assert isinstance(Cache(), ResponseCache)

    def test_guardrail_and_approval(self) -> None:
        class G:
            name = "g"

            async def check(self, content: str, *, stage: Any) -> GuardrailResult:
                return GuardrailResult.ok()

        class A:
            async def request(self, approval: Any) -> ApprovalDecision:
                return ApprovalDecision(decision="approved")

        assert isinstance(G(), Guardrail) and isinstance(A(), ApprovalHandler)
        assert not isinstance(G(), VectorStore)


class TestModels:
    def test_guardrail_results(self) -> None:
        assert GuardrailResult.ok().allowed
        blocked = GuardrailResult.block("pii", kind="phone")
        assert not blocked.allowed and blocked.details == {"kind": "phone"}
        redacted = GuardrailResult.redact("[x]", "email")
        assert redacted.allowed and redacted.content == "[x]"

    def test_approval_decision(self) -> None:
        assert ApprovalDecision(decision="modified", arguments={"a": 1}).approved
        assert not ApprovalDecision(decision="rejected").approved

    def test_vector_models(self) -> None:
        record = VectorRecord(id="1", vector=[0.1, 0.2])  # type: ignore[arg-type]
        assert record.vector == (0.1, 0.2)
        assert VectorMatch(id="1", score=0.9).metadata == {}


class TestHelpers:
    def test_missing_members(self) -> None:
        assert missing_members(FakeProvider(), Provider) == []
        assert missing_members(ChatOnly(), Provider) == ["aclose", "capabilities", "stream"]

    def test_ensure_implements(self) -> None:
        ensure_implements(FakeProvider(), Provider)
        with pytest.raises(ConfigurationError, match="missing aclose, capabilities, stream"):
            ensure_implements(ChatOnly(), Provider, label="my-provider")
