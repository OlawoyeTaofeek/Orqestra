# tests/unit/llm/providers/test_media.py
"""Embeddings, images, video, speech and transcription by model name. A fake Hub client; no network."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx2
import pytest

import orqestra as oq
from orqestra.core.errors import (
    InvalidRequestError,
    InvalidResponseError,
    ProviderError,
    UnknownProviderError,
    UnsupportedFeatureError,
)
from orqestra.providers import GroqProvider, HuggingFaceHub, TogetherProvider

PNG_HEAD = b"\x89PNG\r\n\x1a\n"


class Matrix:
    """Stands in for the numpy array the Hub client returns."""

    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = rows

    def tolist(self) -> list[list[float]]:
        return self.rows


class FakeClient:
    """Records each call and returns what the real AsyncInferenceClient returns."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.fail: Exception | None = None

    async def _note(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.calls.append((name, args, kwargs))

        if self.fail is not None:
            raise self.fail

    async def feature_extraction(self, text: Any, **kwargs: Any) -> Matrix:
        await self._note("feature_extraction", text, **kwargs)

        return Matrix([[float(i), 0.5] for i, _ in enumerate(text)])

    async def text_to_image(self, prompt: str, **kwargs: Any) -> Any:
        await self._note("text_to_image", prompt, **kwargs)
        from PIL import Image

        return Image.new("RGB", (kwargs.get("width", 64), kwargs.get("height", 32)), "red")

    async def text_to_video(self, prompt: str, **kwargs: Any) -> bytes:
        await self._note("text_to_video", prompt, **kwargs)

        return b"\x00\x00\x00\x18ftypmp42" + b"0" * 20

    async def text_to_speech(self, text: str, **kwargs: Any) -> bytes:
        await self._note("text_to_speech", text, **kwargs)

        return b"RIFF\x00\x00\x00\x00WAVEfmt "

    async def automatic_speech_recognition(self, audio: Any, **kwargs: Any) -> Any:
        await self._note("automatic_speech_recognition", audio, **kwargs)

        class Out:
            text = "good morning lagos"

        return Out()


@pytest.fixture()
def hub() -> Any:
    client = FakeClient()
    oq.media.register_media_provider("fakehub", lambda: HuggingFaceHub(client=client, name="fakehub"), replace=True)
    yield client
    oq.media.unregister_media_provider("fakehub")


def test_embeddings_come_back_in_input_order_with_the_bare_model_id(hub: FakeClient) -> None:
    response = oq.embed("fakehub:BAAI/bge-m3:fastest").invoke(["a", "b", "c"], dimensions=2)

    assert response.embeddings == [[0.0, 0.5], [1.0, 0.5], [2.0, 0.5]]
    assert response.provider == "fakehub" and response.model == "BAAI/bge-m3"  # the ":fastest" policy is not part of the id
    name, args, kwargs = hub.calls[0]
    assert name == "feature_extraction" and args[0] == ["a", "b", "c"] and kwargs == {"model": "BAAI/bge-m3", "dimensions": 2}


def test_a_single_string_is_a_list_of_one(hub: FakeClient) -> None:
    assert len(oq.embed("fakehub:m").invoke("one text").embeddings) == 1


def test_a_wrong_number_of_vectors_is_refused(hub: FakeClient) -> None:
    async def short(text: Any, **kwargs: Any) -> Matrix:
        return Matrix([[1.0]])

    hub.feature_extraction = short  # type: ignore[method-assign]

    with pytest.raises(InvalidResponseError, match="one per input"):
        oq.embed("fakehub:m").invoke(["a", "b"])


def test_an_image_is_png_bytes_that_can_be_saved(hub: FakeClient, tmp_path: Path) -> None:
    picture = oq.image("fakehub:black-forest-labs/FLUX.1-dev").invoke("a market", width=80, height=40, seed=7)

    assert picture.data.startswith(PNG_HEAD) and picture.media_type == "image/png"
    assert (picture.width, picture.height) == (80, 40) and picture.cost_usd is None  # unknown cost, never 0
    assert hub.calls[0][2] == {"model": "black-forest-labs/FLUX.1-dev", "width": 80, "height": 40, "seed": 7}
    saved = picture.save(tmp_path / "out" / f"market{picture.extension}")

    assert saved.name == "market.png" and saved.read_bytes() == picture.data


def test_video_and_speech_media_types_are_read_from_the_bytes(hub: FakeClient) -> None:
    clip = oq.video("fakehub:v").invoke("waves", steps=4)
    voice = oq.speak("fakehub:s").invoke("Good morning")

    assert clip.media_type == "video/mp4" and clip.extension == ".mp4"
    assert voice.media_type == "audio/wav" and voice.extension == ".wav"
    assert hub.calls[0][2] == {"model": "v", "num_inference_steps": 4}


def test_transcription_takes_bytes_a_path_or_refuses_a_missing_file(hub: FakeClient, tmp_path: Path) -> None:
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF....WAVE")

    assert oq.transcribe("fakehub:w").invoke(b"bytes").text == "good morning lagos"
    assert oq.transcribe("fakehub:w").invoke(audio).text == "good morning lagos"

    with pytest.raises(InvalidRequestError, match="not found"):
        oq.transcribe("fakehub:w").invoke(tmp_path / "missing.wav")


def test_a_failure_inside_the_hub_client_becomes_an_orqestra_error(hub: FakeClient) -> None:
    hub.fail = RuntimeError("backend down")

    with pytest.raises(ProviderError):
        oq.image("fakehub:m").invoke("x")


def test_the_backend_suffix_picks_the_client_provider() -> None:
    assert HuggingFaceHub.split_model("org/model:fal-ai") == ("org/model", "fal-ai")
    assert HuggingFaceHub.split_model("org/model") == ("org/model", "auto")
    assert HuggingFaceHub.split_model("org/model:cheapest") == ("org/model", "auto")  # a chat policy word means auto


def test_a_provider_without_the_kind_refuses_before_needing_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(UnsupportedFeatureError, match="images"):
        oq.image("groq:some-model").invoke("x")

    with pytest.raises(UnsupportedFeatureError, match="embeddings"):
        oq.embed("groq:some-model").invoke("x")  # Groq has no embeddings endpoint

    with pytest.raises(UnknownProviderError):
        oq.image("nowhere:m").invoke("x")


def test_openai_style_providers_that_serve_embeddings_use_the_standard_endpoint() -> None:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        rows = [{"index": 1, "embedding": [0.2, 0.2]}, {"index": 0, "embedding": [0.1, 0.1]}]  # out of order on purpose

        return httpx2.Response(200, json={"data": rows, "model": "m", "usage": {"prompt_tokens": 10}})

    provider = TogetherProvider(api_key="k", transport=httpx2.MockTransport(handler))
    response = asyncio.run(provider.embed(oq.types.EmbeddingRequest(input=["a", "b"], model="m", dimensions=2)))

    assert response.embeddings == [[0.1, 0.1], [0.2, 0.2]] and response.usage.input_tokens == 10
    assert str(seen[0].url).endswith("/embeddings") and b'"dimensions":2' in seen[0].content.replace(b" ", b"")

    with pytest.raises(UnsupportedFeatureError):
        asyncio.run(GroqProvider(api_key="k").embed(oq.types.EmbeddingRequest(input=["a"], model="m")))


def test_the_new_protocols_are_recognised() -> None:
    hub = HuggingFaceHub(client=FakeClient())

    assert isinstance(hub, oq.protocols.EmbeddingProvider) and isinstance(hub, oq.protocols.ImageProvider)
    assert isinstance(hub, oq.protocols.VideoProvider) and isinstance(hub, oq.protocols.SpeechProvider) and isinstance(hub, oq.protocols.TranscriptionProvider)


class _PricedEmbeddings:
    """An embeddings provider that reports token counts (and optionally its own cost)."""

    supports_embeddings = True

    def __init__(self, tokens: int, cost: float | None = None) -> None:
        self.tokens, self.cost = tokens, cost

    async def embed(self, request: oq.types.EmbeddingRequest) -> oq.types.EmbeddingResponse:
        texts = [request.input] if isinstance(request.input, str) else list(request.input)
        usage = oq.types.Usage(input_tokens=self.tokens, total_tokens=self.tokens, cost_usd=self.cost)
        return oq.types.EmbeddingResponse(embeddings=[[0.0] for _ in texts], model=request.model, provider="openai", usage=usage)


@pytest.mark.parametrize(
    ("model", "tokens", "own_cost", "expected"),
    [
        ("text-embedding-3-small", 1_000_000, None, 0.02),  # the catalog's $0.02 per million tokens
        ("text-embedding-3-small", 0, None, None),  # no token count: unknown, not zero
        ("text-embedding-3-small", 500, 0.5, 0.5),  # the provider's own figure wins
        ("not-in-the-catalog", 1000, None, None),  # unpriced: unknown
    ],
)
def test_embedding_cost_comes_from_the_catalog_unit_price(model: str, tokens: int, own_cost: float | None, expected: float | None) -> None:
    from orqestra.llm.media import _priced

    response = asyncio.run(_PricedEmbeddings(tokens, own_cost).embed(oq.types.EmbeddingRequest(input=["a"], model=model)))
    priced = _priced(response, "openai", model)
    assert priced.usage.cost_usd == pytest.approx(expected) if expected is not None else priced.usage.cost_usd is None
    if expected is not None and own_cost is None:
        assert priced.usage.price_source == "catalog" and priced.usage.price_checked_on is not None


class _Flaky:
    """An embeddings provider whose first ``failures`` calls raise ``error``."""

    supports_embeddings = True
    name = "flaky"

    def __init__(self, failures: int, error: Exception) -> None:
        self.failures, self.error, self.calls = failures, error, 0

    async def embed(self, request: oq.types.EmbeddingRequest) -> oq.types.EmbeddingResponse:
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return oq.types.EmbeddingResponse(embeddings=[[1.0]], model=request.model, provider="flaky")


def _flaky(monkeypatch: pytest.MonkeyPatch, failures: int, error: Exception) -> _Flaky:
    provider = _Flaky(failures, error)
    oq.media.register_media_provider("flaky", lambda: provider, replace=True)
    monkeypatch.setattr("orqestra.llm.media._instances", {})
    return provider


FAST = oq.Retry(max_attempts=3, initial_delay=0.0, max_delay=0.0, jitter=False)


def test_a_dropped_connection_while_embedding_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    from orqestra.core.errors import ProviderConnectionError

    provider = _flaky(monkeypatch, 1, ProviderConnectionError("All connection attempts failed", provider="flaky"))
    try:
        response = oq.media.embed("flaky:m", retry=FAST).invoke("text")
    finally:
        oq.media.unregister_media_provider("flaky")
    assert response.embeddings == [[1.0]] and provider.calls == 2


def test_a_bad_key_while_embedding_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    from orqestra.core.errors import AuthenticationError

    provider = _flaky(monkeypatch, 5, AuthenticationError("bad key", provider="flaky"))
    try:
        with pytest.raises(AuthenticationError):
            oq.media.embed("flaky:m", retry=FAST).invoke("text")
    finally:
        oq.media.unregister_media_provider("flaky")
    assert provider.calls == 1


def test_embedding_retries_end_with_retry_exhausted(monkeypatch: pytest.MonkeyPatch) -> None:
    from orqestra.core.errors import ProviderConnectionError, RetryExhaustedError

    provider = _flaky(monkeypatch, 9, ProviderConnectionError("down", provider="flaky"))
    try:
        with pytest.raises(RetryExhaustedError) as caught:
            oq.media.embed("flaky:m", retry=FAST).invoke("text")
    finally:
        oq.media.unregister_media_provider("flaky")
    assert provider.calls == 3 and caught.value.attempts == 3
