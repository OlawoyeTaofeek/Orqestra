# src/orqestra/llm/providers/huggingface/hub.py
"""Hugging Face's own Python client (``huggingface_hub.AsyncInferenceClient``) for every kind except chat.

Chat stays on ``HuggingFaceProvider`` (plain HTTP, no extra dependency). This adapter covers what the
chat endpoint does not: embeddings (feature extraction), text to image, text to video, speech to text and
text to speech. It needs the optional extra::

    pip install "orqestra[huggingface]"        # huggingface_hub, numpy, pillow

Model names are Hub ids, optionally followed by a backend: ``black-forest-labs/FLUX.1-dev`` (Hugging Face
picks a backend, ``provider="auto"``) or ``black-forest-labs/FLUX.1-dev:fal-ai``. The key is read from
``HF_TOKEN``. Not yet exercised against the live service; method names were checked against huggingface_hub 2.3.

Cost is not reported (``usage.cost_usd`` is ``None``): Hugging Face bills each backend at its own rate and
does not return the amount with the result.
"""

from __future__ import annotations

import io
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from orqestra.core.errors import (
    InvalidRequestError,
    InvalidResponseError,
    MissingCredentialsError,
    OrqestraError,
    ProviderNotInstalledError,
    error_from_exception,
)
from orqestra.core.media import (
    ImageRequest,
    ImageResponse,
    SpeechRequest,
    SpeechResponse,
    TranscriptionRequest,
    TranscriptionResponse,
    VideoRequest,
    VideoResponse,
    sniff_media_type,
)
from orqestra.core.settings import DEFAULT_API_KEY_ENV
from orqestra.core.types import EmbeddingRequest, EmbeddingResponse

__all__ = ["HuggingFaceHub"]

_AUTO_WORDS = ("fastest", "cheapest", "preferred")  # chat-router policies: the Hub client calls this "auto"


class HuggingFaceHub:
    """Embeddings, images, video, speech and transcription through ``AsyncInferenceClient``.

    Args:
        api_key: A Hugging Face token with the "Make calls to Inference Providers" permission (default: ``HF_TOKEN``).
        provider: ``"auto"`` (Hugging Face chooses a backend) or one backend name such as ``"fal-ai"``.
        bill_to: Bill an organisation instead of yourself.
        timeout: Seconds for each call.
        client: A ready ``AsyncInferenceClient`` (or a test double); when given, ``api_key`` is not needed.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        provider: str = "auto",
        bill_to: str | None = None,
        timeout: float | None = None,
        client: Any | None = None,
        name: str = "huggingface",
    ) -> None:
        self._name = name
        self.provider = provider
        self.bill_to = bill_to
        self.timeout = timeout
        self._injected = client
        self._clients: dict[str, Any] = {}
        self.api_key = api_key or os.environ.get(DEFAULT_API_KEY_ENV["huggingface"])

        if client is None and not self.api_key:
            raise MissingCredentialsError(provider=name, env_var=DEFAULT_API_KEY_ENV["huggingface"])

    @classmethod
    def from_settings(cls, name: str = "huggingface") -> HuggingFaceHub:
        """Build from ``llm.yml`` (the ``providers: huggingface:`` entry), falling back to ``HF_TOKEN``.

        ``options`` may hold ``provider`` (``"auto"`` or one backend) and ``bill_to``; ``timeout`` and ``api_key`` work as for chat.
        """
        from orqestra.core.settings import get_settings

        settings = get_settings()
        configured = settings.provider(name)
        options = configured.options

        return cls(
            api_key=settings.api_key(name),
            provider=str(options.get("provider") or "auto"),
            bill_to=options.get("bill_to"),
            timeout=configured.timeout,
            name=name,
        )

    @property
    def name(self) -> str:
        return self._name

    def __repr__(self) -> str:
        return f"HuggingFaceHub(provider={self.provider!r})"

    # ------------------------------------------------------------------ client
    @staticmethod
    def split_model(model: str, default_provider: str = "auto") -> tuple[str, str]:
        """``"org/model:fal-ai"`` -> ``("org/model", "fal-ai")``; no suffix, or a chat policy word, means ``auto``."""
        base, _, suffix = model.partition(":")

        return base, (suffix if suffix and suffix not in _AUTO_WORDS else default_provider)

    def _client(self, provider: str) -> Any:
        if self._injected is not None:
            return self._injected

        client = self._clients.get(provider)

        if client is None:
            try:
                from huggingface_hub import AsyncInferenceClient
            except ImportError as exc:
                raise ProviderNotInstalledError(
                    "Hugging Face media models need huggingface_hub.",
                    provider=self._name,
                    package="huggingface_hub",
                    install_command='pip install "orqestra[huggingface]"',
                ) from exc

            client = AsyncInferenceClient(provider=provider, api_key=self.api_key, bill_to=self.bill_to, timeout=self.timeout)  # type: ignore[arg-type]
            self._clients[provider] = client

        return client

    def _prepare(self, model: str | None) -> tuple[Any, str]:
        if not model:
            raise InvalidRequestError("This request has no model.", provider=self._name)

        base, backend = self.split_model(model, self.provider)

        return self._client(backend), base

    async def _call(self, model: str, started: float, awaitable: Any) -> Any:
        try:
            return await awaitable
        except OrqestraError:
            raise
        except Exception as exc:  # noqa: BLE001 - the Hub client raises its own HTTP and network errors
            raise error_from_exception(exc, provider=self._name, model=model) from exc

    @staticmethod
    def _ms(started: float) -> float:
        return (time.perf_counter() - started) * 1000.0

    # --------------------------------------------------------------- embeddings
    async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        client, model = self._prepare(request.model)
        started = time.perf_counter()
        options: dict[str, Any] = {"model": model}

        if request.dimensions is not None:
            options["dimensions"] = request.dimensions

        raw = await self._call(model, started, client.feature_extraction(list(request.input), **options))
        vectors = self._vectors(raw, expected=len(request.input), model=model)

        return EmbeddingResponse(embeddings=vectors, model=model, provider=self._name, request_id=request.request_id, latency_ms=self._ms(started))

    def _vectors(self, raw: Any, *, expected: int, model: str) -> list[list[float]]:
        nested = raw.tolist() if hasattr(raw, "tolist") else raw

        if isinstance(nested, list) and nested and isinstance(nested[0], (int, float)):
            nested = [nested]  # one flat vector

        ok = (
            isinstance(nested, list)
            and len(nested) == expected
            and all(isinstance(row, list) and row and isinstance(row[0], (int, float)) for row in nested)
        )

        if not ok:
            raise InvalidResponseError(
                f"{self._name} returned embeddings in a shape Orqestra cannot use (wanted {expected} vectors, one per input).",
                provider=self._name,
                model=model,
            )

        return [[float(x) for x in row] for row in nested]

    # ------------------------------------------------------------------- image
    async def generate_image(self, request: ImageRequest) -> ImageResponse:
        client, model = self._prepare(request.model)
        started = time.perf_counter()
        options = {
            "model": model,
            "negative_prompt": request.negative_prompt,
            "width": request.width,
            "height": request.height,
            "num_inference_steps": request.steps,
            "guidance_scale": request.guidance_scale,
            "seed": request.seed,
            **request.provider_options.get(self._name, {}),
        }
        image = await self._call(model, started, client.text_to_image(request.prompt, **{k: v for k, v in options.items() if v is not None}))
        buffer = io.BytesIO()

        try:
            image.save(buffer, format="PNG")  # the Hub client returns a PIL image
            width, height = image.size
        except AttributeError as exc:
            raise InvalidResponseError(f"{self._name} returned something that is not an image.", provider=self._name, model=model) from exc

        return ImageResponse(
            data=buffer.getvalue(), media_type="image/png", width=width, height=height,
            model=model, provider=self._name, request_id=request.request_id, latency_ms=self._ms(started),
        )

    # ------------------------------------------------------------------- video
    async def generate_video(self, request: VideoRequest) -> VideoResponse:
        client, model = self._prepare(request.model)
        started = time.perf_counter()
        options = {
            "model": model,
            "negative_prompt": [request.negative_prompt] if request.negative_prompt else None,
            "num_frames": request.num_frames,
            "num_inference_steps": request.steps,
            "guidance_scale": request.guidance_scale,
            "seed": request.seed,
            **request.provider_options.get(self._name, {}),
        }
        data = await self._call(model, started, client.text_to_video(request.prompt, **{k: v for k, v in options.items() if v is not None}))
        data = self._bytes(data, model)

        return VideoResponse(
            data=data, media_type=sniff_media_type(data, "video/mp4"),
            model=model, provider=self._name, request_id=request.request_id, latency_ms=self._ms(started),
        )

    # ------------------------------------------------------------------ speech
    async def speak(self, request: SpeechRequest) -> SpeechResponse:
        client, model = self._prepare(request.model)
        started = time.perf_counter()
        options = {"model": model, **request.provider_options.get(self._name, {})}
        data = self._bytes(await self._call(model, started, client.text_to_speech(request.text, **options)), model)

        return SpeechResponse(
            data=data, media_type=sniff_media_type(data, "audio/wav"),
            model=model, provider=self._name, request_id=request.request_id, latency_ms=self._ms(started),
        )

    # ----------------------------------------------------------- transcription
    async def transcribe(self, request: TranscriptionRequest) -> TranscriptionResponse:
        client, model = self._prepare(request.model)
        started = time.perf_counter()
        audio: bytes | str = request.audio if isinstance(request.audio, bytes) else str(request.audio)

        if isinstance(audio, str) and not audio.startswith(("http://", "https://")) and not Path(audio).is_file():
            raise InvalidRequestError(f"Audio file not found: {audio}", provider=self._name, model=model)

        options = {"model": model, **request.provider_options.get(self._name, {})}
        result = await self._call(model, started, client.automatic_speech_recognition(audio, **options))
        text = result.get("text") if isinstance(result, Mapping) else getattr(result, "text", None)

        if not isinstance(text, str):
            raise InvalidResponseError(f"{self._name} returned a transcript without text.", provider=self._name, model=model)

        return TranscriptionResponse(
            text=text, language=request.language, model=model, provider=self._name,
            request_id=request.request_id, latency_ms=self._ms(started),
        )

    # ----------------------------------------------------------------- helpers
    def _bytes(self, data: Any, model: str) -> bytes:
        if isinstance(data, (bytes, bytearray, memoryview)):
            return bytes(data)

        raise InvalidResponseError(f"{self._name} returned {type(data).__name__}, expected bytes.", provider=self._name, model=model)

    async def aclose(self) -> None:
        for client in [*self._clients.values()]:
            close = getattr(client, "close", None)

            if close is not None:
                result = close()

                if hasattr(result, "__await__"):
                    await result

        self._clients.clear()
