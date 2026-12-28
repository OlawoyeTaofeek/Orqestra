# src/orqestra/llm/media.py
"""Embeddings, images, video, speech and transcription by model name: the same ``provider:model`` strings as chat.

    vectors = await oq.embed("huggingface:BAAI/bge-m3").ainvoke(["first text", "second text"])
    picture = await oq.image("huggingface:black-forest-labs/FLUX.1-dev").ainvoke("a market in Lagos at dusk")
    picture.save("market.png")
    audio = await oq.speak("huggingface:hexgrad/Kokoro-82M").ainvoke("Good morning")
    text = await oq.transcribe("huggingface:openai/whisper-large-v3").ainvoke("meeting.mp3")
    clip = await oq.video("huggingface:Lightricks/LTX-Video").ainvoke("waves on a beach")

Each call is made on an object that remembers the model (``oq.embed(model)`` returns an ``Embedder``). The objects
have the same ``ainvoke`` / ``invoke`` names as every other step (see CHAINS_USAGE.md), so they can be joined with
``>>`` once chains exist. A provider that does not offer a kind refuses it with ``UnsupportedFeatureError`` before
any network call. Model ids in the examples are illustrative: check the Hub for what is currently served.

Not yet connected: budgets, events and trace spans for these calls (they arrive with the Stage 5 tracing work).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Generic, TypeVar

from orqestra.core.errors import UnknownProviderError, UnsupportedFeatureError
from orqestra.core.media import (
    ImageRequest,
    ImageResponse,
    SpeechRequest,
    SpeechResponse,
    TranscriptionRequest,
    TranscriptionResponse,
    VideoRequest,
    VideoResponse,
)
from orqestra.core.protocols import (
    EmbeddingProvider,
    ImageProvider,
    SpeechProvider,
    TranscriptionProvider,
    VideoProvider,
)
from orqestra.core.context import RunContext, current_run_context
from orqestra.core.settings import RetrySettings, get_settings, parse_model_ref
from orqestra.core.types import EmbeddingRequest, EmbeddingResponse
from orqestra.llm.streaming import run_sync

__all__ = [
    "Embedder",
    "ImageGenerator",
    "Speaker",
    "Transcriber",
    "VideoGenerator",
    "embed",
    "image",
    "media_provider_names",
    "register_media_provider",
    "speak",
    "transcribe",
    "unregister_media_provider",
    "video",
]

R = TypeVar("R")
_lock = threading.Lock()
_factories: dict[str, Callable[..., Any]] = {}
_instances: dict[str, Any] = {}


# ------------------------------------------------------------------ registry
def register_media_provider(name: str, factory: Callable[..., Any], *, replace: bool = False) -> None:
    """Make ``"name:model"`` work for the non-chat kinds. ``factory()`` returns an object with the protocol methods it supports."""
    key = name.strip().lower()

    with _lock:
        if key in _factories and not replace:
            raise ValueError(f"A media provider named '{key}' is already registered. Pass replace=True to swap it.")

        _factories[key] = factory
        _instances.pop(key, None)


def unregister_media_provider(name: str) -> None:
    with _lock:
        _factories.pop(name.strip().lower(), None)
        _instances.pop(name.strip().lower(), None)


def media_provider_names() -> list[str]:
    with _lock:
        return sorted(_factories)


def _provider_for(model: str, kind: str, protocol: type, method: str) -> tuple[Any, str]:
    """The provider instance for ``"name:model"`` and the bare model id; refuses a provider that lacks ``kind``."""
    ref = parse_model_ref(model)
    key = ref.provider.lower()

    with _lock:
        instance = _instances.get(key)
        factory = _factories.get(key)

    if instance is None:
        if factory is None:
            from orqestra.llm.registry import get_provider_factory  # embeddings also come from chat providers that serve them

            try:
                factory = get_provider_factory(key)
            except UnknownProviderError:
                raise UnknownProviderError(name=key, kind=f"{kind} provider", available=media_provider_names()) from None

            if key == "openai":  # the default "openai" factory is the Responses adapter; embeddings use the Chat one
                from orqestra.llm.providers.openai import OpenAIChatProvider

                factory = OpenAIChatProvider

            if kind != "embeddings" or not getattr(
                factory, "supports_embeddings", False
            ):  # refuse before building (and before needing a key)
                raise UnsupportedFeatureError(
                    f"{ref.provider} does not offer {kind} through Orqestra. Media providers: {', '.join(media_provider_names()) or 'none'}.",
                    features=[kind],
                    provider=ref.provider,
                    model=ref.model,
                )

        instance = factory()

        with _lock:
            _instances[key] = instance

    serves = isinstance(instance, protocol) and (kind != "embeddings" or getattr(instance, "supports_embeddings", True))

    if not serves or not callable(getattr(instance, method, None)):
        raise UnsupportedFeatureError(
            f"{ref.provider} does not offer {kind} through Orqestra. Media providers: {', '.join(media_provider_names()) or 'none'}.",
            features=[kind],
            provider=ref.provider,
            model=ref.model,
        )

    return instance, ref.model


# ----------------------------------------------------------------- the objects
class _MediaModel(Generic[R]):
    kind = ""

    def __init__(self, model: str, **options: Any) -> None:
        self.model = model
        self.options = options

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.model!r})"

    async def ainvoke(self, value: Any, **overrides: Any) -> R:  # pragma: no cover - implemented below
        raise NotImplementedError

    def invoke(self, value: Any, **overrides: Any) -> R:
        """Synchronous twin. Inside a running event loop, use ``await ...ainvoke(...)``."""
        return run_sync(self.ainvoke(value, **overrides))


class Embedder(_MediaModel[EmbeddingResponse]):
    """Text to vectors. ``ainvoke("text")`` or ``ainvoke(["a", "b"])``; vectors come back in input order.

    A dropped connection, a timeout, a rate limit or a 5xx is retried as chat calls are: with ``retry=``
    (``Retry(max_attempts=...)``), else ``llm.retry`` from the settings. When every attempt fails,
    ``RetryExhaustedError`` is raised, with the last failure as ``last_error``.
    """

    kind = "embeddings"

    def __init__(self, model: str, *, retry: RetrySettings | None = None, **options: Any) -> None:
        super().__init__(model, **options)
        self.retry = retry

    async def ainvoke(self, value: str | list[str] | EmbeddingRequest, **overrides: Any) -> EmbeddingResponse:
        provider, model = _provider_for(self.model, "embeddings", EmbeddingProvider, "embed")

        if isinstance(value, EmbeddingRequest):
            request = value if value.model else value.model_copy(update={"model": model})
        else:
            request = EmbeddingRequest(input=value, model=model, **{**self.options, **overrides})

        from orqestra.llm.retry import run_with_retry

        name = parse_model_ref(self.model).provider.lower()
        policy = self.retry if self.retry is not None else get_settings().llm.retry
        outcome = await run_with_retry(
            lambda: provider.embed(request),
            policy=policy,
            ctx=current_run_context() or RunContext(),
            provider=name,
            model=request.model or model,
        )
        response: EmbeddingResponse = outcome.value

        return _priced(response, name, request.model or model)


def _priced(response: EmbeddingResponse, provider: str, model: str) -> EmbeddingResponse:
    """Fill in the cost of an embedding call from the catalog's per-million-token price, when the provider did not.

    A model the catalog does not price, a price quoted as a minimum ("$0.02+"), or a response without token counts
    keeps ``cost_usd=None`` (unknown, never zero).
    """
    usage = response.usage

    if usage.cost_usd is not None or not usage.input_tokens:
        return response

    from orqestra.llm.capabilities import get_catalog

    catalog = get_catalog(provider)
    price = catalog.unit_price(model) if catalog is not None else None

    if price is None or price.unit != "million_tokens" or price.minimum:
        return response

    priced = usage.model_copy(
        update={
            "cost_usd": usage.input_tokens * price.amount / 1_000_000,
            "price_source": "catalog",
            "price_checked_on": catalog.verified_on if catalog else None,
        }
    )
    return response.model_copy(update={"usage": priced})


class ImageGenerator(_MediaModel[ImageResponse]):
    """Text to image. ``ainvoke("a prompt", width=1024, height=768, seed=7)``."""

    kind = "images"

    async def ainvoke(self, value: str | ImageRequest, **overrides: Any) -> ImageResponse:
        provider, model = _provider_for(self.model, "images", ImageProvider, "generate_image")
        request = (
            value if isinstance(value, ImageRequest) else ImageRequest(prompt=value, model=model, **{**self.options, **overrides})
        )

        return await provider.generate_image(request if request.model else request.model_copy(update={"model": model}))  # type: ignore[no-any-return]


class VideoGenerator(_MediaModel[VideoResponse]):
    """Text to video."""

    kind = "video"

    async def ainvoke(self, value: str | VideoRequest, **overrides: Any) -> VideoResponse:
        provider, model = _provider_for(self.model, "video", VideoProvider, "generate_video")
        request = (
            value if isinstance(value, VideoRequest) else VideoRequest(prompt=value, model=model, **{**self.options, **overrides})
        )

        return await provider.generate_video(request if request.model else request.model_copy(update={"model": model}))  # type: ignore[no-any-return]


class Speaker(_MediaModel[SpeechResponse]):
    """Text to speech."""

    kind = "speech"

    async def ainvoke(self, value: str | SpeechRequest, **overrides: Any) -> SpeechResponse:
        provider, model = _provider_for(self.model, "speech", SpeechProvider, "speak")
        request = (
            value if isinstance(value, SpeechRequest) else SpeechRequest(text=value, model=model, **{**self.options, **overrides})
        )

        return await provider.speak(request if request.model else request.model_copy(update={"model": model}))  # type: ignore[no-any-return]


class Transcriber(_MediaModel[TranscriptionResponse]):
    """Speech to text. ``ainvoke("meeting.mp3")``, a path, or the audio bytes."""

    kind = "transcription"

    async def ainvoke(self, value: bytes | str | Path | TranscriptionRequest, **overrides: Any) -> TranscriptionResponse:
        provider, model = _provider_for(self.model, "transcription", TranscriptionProvider, "transcribe")
        request = (
            value
            if isinstance(value, TranscriptionRequest)
            else TranscriptionRequest(audio=value, model=model, **{**self.options, **overrides})
        )

        return await provider.transcribe(request if request.model else request.model_copy(update={"model": model}))  # type: ignore[no-any-return]


# ------------------------------------------------------------- entry points
def embed(model: str, **options: Any) -> Embedder:
    """An embedding model: text in, vectors of numbers out.

    Embeddings power search by meaning. A knowledge base (``orqestra.knowledge``) calls an embedder for you;
    use one directly for your own similarity search or clustering. Embeddings work through OpenAI, Mistral,
    Together, Fireworks, Qwen, Ollama and Hugging Face. Calls made this way are not yet counted in budgets or
    traces; a knowledge base's are.

    Args:
        model: ``"provider:model"``, such as ``"openai:text-embedding-3-small"`` or
            ``"ollama:nomic-embed-text"``.
        **options: Options for every call, such as ``dimensions=256``.

    Returns:
        An ``Embedder``. ``invoke(texts)`` (or ``await ainvoke(texts)``) returns an ``EmbeddingResponse``
        with ``embeddings`` (one vector per text, in order) and ``usage``.

    Example:
        ```python
        import orqestra as oq

        embedder = oq.embed("openai:text-embedding-3-small", dimensions=256)
        response = embedder.invoke(["first text", "second text"])
        print(len(response.embeddings), len(response.embeddings[0]))   # 2 256
        ```
    """
    return Embedder(model, **options)


def image(model: str, **options: Any) -> ImageGenerator:
    """An image generation model, through Hugging Face for now (``pip install "orqestra[huggingface]"``).

    Args:
        model: ``"huggingface:<model>"``, such as ``"huggingface:black-forest-labs/FLUX.1-dev"``.
        **options: Options for every call (size, steps...), as the model accepts them.

    Returns:
        An ``ImageGenerator``. ``invoke(prompt)`` returns an ``ImageResponse``; ``save(path)`` writes it.

    Example:
        ```python
        picture = oq.image("huggingface:black-forest-labs/FLUX.1-dev").invoke("a market in Lagos at dusk")
        picture.save("market.png")
        ```
    """
    return ImageGenerator(model, **options)


def video(model: str, **options: Any) -> VideoGenerator:
    """A video generation model, through Hugging Face for now (``pip install "orqestra[huggingface]"``).

    Args:
        model: ``"huggingface:<model>"``.
        **options: Options for every call, as the model accepts them.

    Returns:
        A ``VideoGenerator``. ``invoke(prompt)`` returns a ``VideoResponse``.
    """
    return VideoGenerator(model, **options)


def speak(model: str, **options: Any) -> Speaker:
    """A text-to-speech model, through Hugging Face for now (``pip install "orqestra[huggingface]"``).

    Args:
        model: ``"huggingface:<model>"``, such as ``"huggingface:hexgrad/Kokoro-82M"``.
        **options: Options for every call (voice, speed...), as the model accepts them.

    Returns:
        A ``Speaker``. ``invoke(text)`` returns a ``SpeechResponse`` with the audio; ``save(path)`` writes it.

    Example:
        ```python
        oq.speak("huggingface:hexgrad/Kokoro-82M").invoke("Good morning").save("good-morning.wav")
        ```
    """
    return Speaker(model, **options)


def transcribe(model: str, **options: Any) -> Transcriber:
    """A speech-to-text model, through Hugging Face for now (``pip install "orqestra[huggingface]"``).

    Args:
        model: ``"huggingface:<model>"``, such as ``"huggingface:openai/whisper-large-v3"``.
        **options: Options for every call, as the model accepts them.

    Returns:
        A ``Transcriber``. ``invoke(audio)`` takes the audio's bytes or a file path, and returns a
        ``TranscriptionResponse`` with ``text`` (and ``language`` when the model reports it).

    Example:
        ```python
        text = oq.transcribe("huggingface:openai/whisper-large-v3").invoke("meeting.mp3").text
        ```
    """
    return Transcriber(model, **options)


def _register_builtins() -> None:
    from orqestra.llm.providers.huggingface import HuggingFaceHub

    register_media_provider("huggingface", HuggingFaceHub.from_settings, replace=True)  # reads llm.yml, then HF_TOKEN


_register_builtins()
