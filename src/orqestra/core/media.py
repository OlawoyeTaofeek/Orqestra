# src/orqestra/core/media.py
"""Requests and responses for the model kinds that are not chat: images, video, speech and transcription.

Embeddings keep their types in ``core.types`` (``EmbeddingRequest`` and ``EmbeddingResponse``).

Media comes back as plain ``bytes`` plus a media type, never a PIL image or any other library
object, so the public API needs no imaging library. Every response names the provider and model that
produced it and carries ``usage.cost_usd`` (``None`` when the price is not known, never 0).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field

from orqestra.core.errors import InvalidRequestError
from orqestra.core.ids import new_request_id
from orqestra.core.models import OrqestraModel
from orqestra.core.usage import Usage

__all__ = [
    "ImageRequest",
    "ImageResponse",
    "SpeechRequest",
    "SpeechResponse",
    "TranscriptionRequest",
    "TranscriptionResponse",
    "VideoRequest",
    "VideoResponse",
    "sniff_media_type",
]


def sniff_media_type(data: bytes, default: str = "application/octet-stream") -> str:
    """The media type of ``data`` from its first bytes (PNG, JPEG, WebP, GIF, WAV, MP3, OGG, FLAC, MP4, WebM)."""
    head = data[:16]

    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"

    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"

    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"

    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "audio/wav"

    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"

    if head.startswith(b"ID3") or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "audio/mpeg"

    if head.startswith(b"OggS"):
        return "audio/ogg"

    if head.startswith(b"fLaC"):
        return "audio/flac"

    if head[4:8] == b"ftyp":
        return "video/mp4"

    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"

    return default


class _MediaRequest(OrqestraModel):
    validation_error_class = InvalidRequestError

    model: str | None = None
    timeout: float | None = Field(default=None, gt=0)
    provider_options: dict[str, dict[str, Any]] = Field(default_factory=dict)
    request_id: str = Field(default_factory=new_request_id)


class _MediaResponse(OrqestraModel):
    model: str
    provider: str
    usage: Usage = Field(default_factory=Usage)
    request_id: str = Field(default_factory=new_request_id)
    latency_ms: float | None = Field(default=None, ge=0)

    @property
    def cost_usd(self) -> float | None:
        return self.usage.cost_usd


class _BinaryResponse(_MediaResponse):
    data: bytes = Field(repr=False)
    media_type: str = "application/octet-stream"

    def save(self, path: str | Path) -> Path:
        """Write the bytes to ``path`` and return it. Add the right extension yourself (see ``extension``)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.data)

        return target

    @property
    def extension(self) -> str:
        """A file extension for ``media_type`` (``".png"``), or ``""`` when unknown."""
        return {
            "image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/gif": ".gif",
            "audio/wav": ".wav", "audio/mpeg": ".mp3", "audio/ogg": ".ogg", "audio/flac": ".flac",
            "video/mp4": ".mp4", "video/webm": ".webm",
        }.get(self.media_type, "")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r}, provider={self.provider!r}, media_type={self.media_type!r}, bytes={len(self.data)})"


# ---------------------------------------------------------------- images
class ImageRequest(_MediaRequest):
    """Text to image."""

    prompt: str = Field(min_length=1)
    negative_prompt: str | None = None
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    steps: int | None = Field(default=None, gt=0)
    guidance_scale: float | None = Field(default=None, ge=0)
    seed: int | None = None


class ImageResponse(_BinaryResponse):
    media_type: str = "image/png"
    width: int | None = None
    height: int | None = None


# ---------------------------------------------------------------- video
class VideoRequest(_MediaRequest):
    """Text to video."""

    prompt: str = Field(min_length=1)
    negative_prompt: str | None = None
    num_frames: int | None = Field(default=None, gt=0)
    steps: int | None = Field(default=None, gt=0)
    guidance_scale: float | None = Field(default=None, ge=0)
    seed: int | None = None


class VideoResponse(_BinaryResponse):
    media_type: str = "video/mp4"


# ---------------------------------------------------------------- speech
class SpeechRequest(_MediaRequest):
    """Text to speech."""

    text: str = Field(min_length=1)
    voice: str | None = None
    format: str | None = None  # "mp3", "wav" ... where the provider lets you choose


class SpeechResponse(_BinaryResponse):
    media_type: str = "audio/wav"


# ---------------------------------------------------------------- transcription
class TranscriptionRequest(_MediaRequest):
    """Speech to text. ``audio`` is the audio bytes, or a path to a file."""

    audio: bytes | str | Path
    language: str | None = None


class TranscriptionResponse(_MediaResponse):
    text: str
    language: str | None = None
