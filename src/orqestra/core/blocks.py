# pyright: reportIncompatibleVariableOverride=false
# Subclasses narrow a field to a Literal (``role``, ``source_type``) so pydantic can
# discriminate the union. That is intentional and safe (the fields are frozen);
# pyright flags it only because it treats every attribute as mutable.
"""Content blocks for the Orqestra SDK.

A *block* (also called a *part*) is one piece of message content: text, an
image, a reasoning trace, a tool call. Messages (``core.messages``) are made of
blocks. This module is the lower of the two layers and never imports
``messages`` at module load time.

Naming
------
The canonical class names are ``*Part`` (``TextPart``, ``ImagePart`` ...). Every
one also has a ``*Block`` alias (``TextBlock``, ``ImageBlock``, ``ThinkingBlock``
...). They are the *same classes*, so ``isinstance`` works with either name::

    ========================  ==========================  =======================
    Canonical                 Alias                       Wire ``type``
    ========================  ==========================  =======================
    ``TextPart``              ``TextBlock``               ``text``
    ``ImagePart``             ``ImageBlock``              ``image``
    ``AudioPart``             ``AudioBlock``              ``audio``
    ``VideoPart``             ``VideoBlock``              ``video``
    ``DocumentPart``          ``DocumentBlock``           ``document``
    ``ReasoningPart``         ``ThinkingBlock``           ``reasoning``
    ``ProviderPart``          ``ProviderBlock``           ``provider``
    ``ToolCall``              ``ToolCallBlock``           (lives on AIMessage)
    ``ToolResult``            ``ToolResultBlock``         (becomes ToolMessage)
    ========================  ==========================  =======================

Design rules
------------
1. **Neutral first, lossless always.** Anything provider-specific that must
   survive a round trip (Anthropic thinking signatures, Gemini thought
   signatures, OpenAI reasoning items, cache hints) lives in ``provider_data``
   keyed by provider name, never in the neutral fields.
2. **Immutable values.** Blocks are frozen. Derive a changed copy with
   ``block.evolve(...)`` (validated), not ``model_copy(update=...)``.
3. **Lenient in, strict out.** ``coerce_part`` accepts the shapes people have
   (strings and OpenAI / Anthropic / Gemini style dicts); what it returns is
   fully validated. Bad input raises ``InvalidMessageError``.
4. **Safe to log.** Binary payloads, signatures and raw tool arguments are
   excluded from ``repr``; ``describe()`` gives a one-line summary that never
   contains raw data.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import datetime as _dt
import decimal
import enum
import json
import math
import mimetypes
import re
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self
from urllib.parse import unquote_to_bytes

from pydantic import BaseModel, Field, field_validator, model_validator

from .errors import InvalidMessageError
from .ids import new_call_id
from .models import OrqestraModel

if TYPE_CHECKING:  # pragma: no cover - import cycle guard
    from .messages import ToolMessage

__all__ = [
    # helpers
    "BinarySourceType",
    "ImageDetail",
    "coerce_part",
    "normalise_content",
    "parse_data_url",
    "parse_tool_arguments",
    "to_json_text",
    # supporting models
    "CacheControl",
    "Citation",
    "Refusal",
    # parts
    "AudioPart",
    "DocumentPart",
    "ImagePart",
    "ProviderPart",
    "ReasoningPart",
    "TextPart",
    "VideoPart",
    # unions / type aliases
    "Block",
    "ContentInput",
    "ContentItem",
    "ContentPart",
    "MessageContent",
    "TOOL_RESULT_PARTS",
    # block-named aliases
    "AudioBlock",
    "DocumentBlock",
    "ImageBlock",
    "ProviderBlock",
    "TextBlock",
    "ThinkingBlock",
    "ToolCallBlock",
    "ToolResultBlock",
    "VideoBlock",
    # tools
    "ToolCall",
    "ToolResult",
]

# ============================================================================
# HELPERS
# ============================================================================

ImageDetail = Literal["auto", "low", "high"]
BinarySourceType = Literal["url", "base64", "file_id"]

_DATA_URL_RE = re.compile(
    r"^data:(?P<media>[^;,]*)(?P<params>(?:;[^;,]*)*?)(?P<b64>;base64)?,(?P<payload>.*)$",
    re.DOTALL | re.IGNORECASE,
)


def parse_data_url(url: str) -> tuple[str | None, str]:
    """Split a ``data:`` URL into ``(media_type, base64_payload)``.

    Percent-encoded (non-base64) payloads are re-encoded as base64 so callers
    always receive a canonical base64 string.

    Raises:
        ValueError: The URL is not a well-formed ``data:`` URL.
    """
    match = _DATA_URL_RE.match(url.strip())

    if match is None:
        raise ValueError("Malformed data URL.")

    payload = match.group("payload")

    if match.group("b64"):
        encoded = "".join(payload.split())
    else:
        encoded = base64.b64encode(unquote_to_bytes(payload)).decode("ascii")

    return (match.group("media") or None), encoded


def _read_file(
    file_path: str | Path,
    *,
    media_type: str | None,
    family: str | None,
    what: str,
) -> tuple[str, str, str]:
    """Read a file and return ``(base64_data, media_type, filename)``."""
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"{what} file not found: {path}")

    resolved = media_type or mimetypes.guess_type(path.name)[0]

    if resolved is None or (family and not resolved.startswith(f"{family}/")):
        raise ValueError(
            f"Cannot determine a {family or 'valid'} media type for "
            f"'{path.name}'. Pass media_type explicitly."
        )

    encoded = base64.b64encode(path.read_bytes()).decode("ascii")

    return encoded, resolved, path.name


def _decode_base64(data: str, *, validate: bool) -> bytes:
    """Decode base64 tolerating missing ``=`` padding (common in data URLs)."""
    padded = data + "=" * (-len(data) % 4)

    return base64.b64decode(padded, validate=validate)


def parse_tool_arguments(name: str, raw: Any) -> dict[str, Any]:
    """Normalise tool-call arguments into a dict.

    Accepts ``None`` (no arguments), a mapping, or a JSON string. An empty
    string, or the JSON literal ``null``, means "no arguments" because several
    providers stream exactly that for tools without parameters.

    Raises:
        ValueError: The string is not valid JSON, or not a JSON object.
        TypeError: Unsupported argument type.
    """
    if raw is None:
        return {}

    if isinstance(raw, Mapping):
        return dict(raw)

    if isinstance(raw, str):
        if not raw.strip():
            return {}

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON arguments for tool '{name}': {exc.msg}.") from exc

        if parsed is None:
            return {}

        if not isinstance(parsed, dict):
            raise ValueError(f"Arguments for tool '{name}' must decode to a JSON object.")

        return parsed

    raise TypeError(f"Unsupported tool arguments type for '{name}': {type(raw).__name__}")


# ----------------------------------------------------------------------
# Safe JSON encoding (tool results)
# ----------------------------------------------------------------------

_MAX_JSON_DEPTH = 40


def _jsonable(value: Any, path: frozenset[int] = frozenset(), depth: int = 0) -> Any:
    """Convert nearly any Python value into JSON-compatible data.

    Never raises. Handles pydantic models, dataclasses, enums, dates, decimals,
    paths, sets, non-string dict keys and circular references; anything else
    becomes its ``repr``.
    """
    if value is None or isinstance(value, (bool, str)):
        return value

    if isinstance(value, enum.Enum):
        return _jsonable(value.value, path, depth)

    if isinstance(value, int):
        return int(value)

    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)

    if id(value) in path:
        return "<circular reference>"

    if depth >= _MAX_JSON_DEPTH:
        return repr(value)

    inner = path | {id(value)}

    try:
        if isinstance(value, BaseModel):
            return _jsonable(value.model_dump(mode="python"), inner, depth + 1)

        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return {
                f.name: _jsonable(getattr(value, f.name), inner, depth + 1)
                for f in dataclasses.fields(value)
            }

        if isinstance(value, Mapping):
            return {
                (k if isinstance(k, str) else str(k)): _jsonable(v, inner, depth + 1)
                for k, v in value.items()
            }

        if isinstance(value, (set, frozenset)):
            items = [_jsonable(v, inner, depth + 1) for v in value]
            return sorted(items, key=repr)

        if isinstance(value, (list, tuple)):
            return [_jsonable(v, inner, depth + 1) for v in value]

        if isinstance(value, (_dt.datetime, _dt.date, _dt.time)):
            return value.isoformat()

        if isinstance(value, (decimal.Decimal, uuid.UUID, Path)):
            return str(value)

        if isinstance(value, (bytes, bytearray, memoryview)):
            return f"<{len(value)} bytes>"

        if isinstance(value, BaseException):
            return f"{type(value).__name__}: {value}"
    except Exception:  # a hostile __repr__/__iter__ must not break a tool call
        pass

    try:
        return repr(value)
    except Exception:
        return f"<unrepresentable {type(value).__name__}>"


def to_json_text(value: Any, *, max_chars: int | None = None, indent: int | None = None) -> str:
    """Render any Python value as text a model can read. Never raises.

    Strings pass through unchanged. Everything else is JSON-encoded via
    ``_jsonable`` (see its notes). When ``max_chars`` is set the result is cut
    to that length with a visible marker, so a huge tool output cannot blow the
    context window.
    """
    text = value if isinstance(value, str) else json.dumps(_jsonable(value), ensure_ascii=False, indent=indent)

    if max_chars is not None and len(text) > max_chars:
        return f"{text[:max_chars]}... [truncated {len(text) - max_chars} chars]"

    return text


# ============================================================================
# SUPPORTING MODELS
# ============================================================================


class _BlockModel(OrqestraModel):
    """Base for every block-level model: failures surface as ``InvalidMessageError``."""

    validation_error_class = InvalidMessageError


class CacheControl(_BlockModel):
    """Prompt-caching hint attached to a content part.

    Adapters that support explicit caching (Anthropic, Bedrock ...) map this to
    their native mechanism; adapters that cache automatically ignore it.

    Both fields are free-form hints interpreted by the adapter (for example
    ``type="ephemeral"``, ``ttl="5m"`` or ``"1h"`` for Anthropic). They are not
    tied to one provider's vocabulary, so a future provider with a different
    cache API needs no change here. Adapters ignore values they do not
    understand.
    """

    type: str = "ephemeral"
    ttl: str | None = None


class Citation(_BlockModel):
    """A reference from generated text back to a source."""

    title: str | None = None
    url: str | None = None
    cited_text: str | None = None
    start_index: int | None = None
    end_index: int | None = None
    provider_data: dict[str, Any] = Field(default_factory=dict)


class Refusal(_BlockModel):
    """A structured model refusal, kept apart from ordinary text so applications
    can tell "the model declined" from "the model answered"."""

    reason: str
    provider_data: dict[str, Any] = Field(default_factory=dict)


# ============================================================================
# CONTENT PARTS
# ============================================================================


class _PartBase(_BlockModel):
    """Fields and behaviour shared by every content part."""

    cache_control: CacheControl | None = None
    provider_data: dict[str, Any] = Field(default_factory=dict)

    def describe(self) -> str | None:
        """One-line, payload-free summary for logs and terminals.

        ``None`` means "plain text, nothing worth a placeholder".
        """
        return f"{getattr(self, 'type', type(self).__name__)}"


class _BinaryPart(_PartBase):
    """Shared behaviour for parts whose payload is a URL, base64 data or a
    provider file reference.

    ``data:`` URLs are unpacked automatically into canonical base64, and base64
    payloads are validated on construction. The payload is hidden from ``repr``
    so logs and tracebacks stay readable.
    """

    source_type: str
    data: str = Field(repr=False)
    media_type: str | None = None

    @property
    def text(self) -> str:
        """Always empty: only text and reasoning blocks carry text (lets ``part.text`` type-check on any block)."""
        return ""

    @model_validator(mode="before")
    @classmethod
    def _unpack_data_url(cls, values: Any) -> Any:
        if not isinstance(values, Mapping):
            return values

        data = values.get("data")

        if isinstance(data, str) and data[:5].lower() == "data:" and values.get("source_type") != "text":
            media_type, payload = parse_data_url(data)
            values = dict(values)
            values["source_type"] = "base64"
            values["data"] = payload

            if media_type and not values.get("media_type"):
                values["media_type"] = media_type

        return values

    @field_validator("data")
    @classmethod
    def _data_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Content data cannot be empty.")

        return value

    @model_validator(mode="after")
    def _validate_payload(self) -> Self:
        if self.source_type == "base64":
            try:
                _decode_base64(self.data, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError("Content data is not valid base64.") from exc

        return self

    @property
    def size_bytes(self) -> int | None:
        """Exact decoded size for base64 sources; ``None`` otherwise."""
        if self.source_type != "base64":
            return None

        return len(self.data) * 3 // 4 - self.data.count("=", -2)

    def to_bytes(self) -> bytes:
        """Decode a base64 source into raw bytes."""
        if self.source_type != "base64":
            raise ValueError(f"Only base64 sources can be decoded (source_type='{self.source_type}').")

        return _decode_base64(self.data, validate=False)

    def to_url(self) -> str:
        """URL-style string: remote URLs unchanged, base64 as a ``data:`` URL."""
        if self.source_type == "url":
            return self.data

        if self.source_type == "base64":
            if not self.media_type:
                raise ValueError("A media_type is required to build a data URL.")

            return f"data:{self.media_type};base64,{self.data}"

        raise ValueError(f"'{self.source_type}' sources have no URL representation.")

    def describe(self) -> str | None:
        kind = getattr(self, "type", "binary")

        if self.source_type == "url":
            return f"{kind}: {self.data}"

        if self.source_type == "file_id":
            return f"{kind}: file {self.data}"

        if self.source_type == "text":
            return f"{kind}: text, {len(self.data)} chars"

        label = getattr(self, "filename", None) or self.media_type or "binary"

        return f"{kind}: {label}, {(self.size_bytes or 0) / 1024:.1f} KB"


class TextPart(_PartBase):
    """Plain text content, optionally carrying citations."""

    type: Literal["text"] = "text"
    text: str
    citations: list[Citation] = Field(default_factory=list)

    @classmethod
    def from_text(cls, text: str) -> Self:
        return cls(text=text)

    def describe(self) -> str | None:
        return None


class ImagePart(_BinaryPart):
    """An image in a message, for models that can see.

    Build one with ``from_url``, ``from_file``, ``from_bytes``, ``from_base64`` or ``from_file_id`` (a file
    already uploaded to the provider). ``data:`` URLs are unpacked automatically. Sending an image to a model
    that cannot read images is refused before anything is sent, so nothing is billed.

    Attributes:
        detail: ``"auto"`` (default), ``"low"`` or ``"high"``: a resolution hint for providers that have one
            (OpenAI); others ignore it.

    Example:
        ```python
        import orqestra as oq

        photo = oq.ImagePart.from_url("https://example.com/receipt.jpg")
        # or: oq.ImagePart.from_file("receipt.jpg")

        answer = oq.LLM("openai:gpt-4o-mini").chat([oq.user("What is the total on this receipt?", photo)])
        ```
    """

    type: Literal["image"] = "image"
    source_type: BinarySourceType = "url"
    detail: ImageDetail = "auto"

    @classmethod
    def from_url(cls, url: str, *, media_type: str | None = None, detail: ImageDetail = "auto") -> Self:
        return cls(source_type="url", data=url, media_type=media_type, detail=detail)

    @classmethod
    def from_file(
        cls, file_path: str | Path, *, media_type: str | None = None, detail: ImageDetail = "auto"
    ) -> Self:
        """Read a local image (media type guessed from the extension). Blocking I/O."""
        encoded, resolved, _ = _read_file(file_path, media_type=media_type, family="image", what="Image")

        return cls(source_type="base64", data=encoded, media_type=resolved, detail=detail)

    @classmethod
    def from_bytes(cls, data: bytes, *, media_type: str, detail: ImageDetail = "auto") -> Self:
        return cls(
            source_type="base64",
            data=base64.b64encode(data).decode("ascii"),
            media_type=media_type,
            detail=detail,
        )

    @classmethod
    def from_base64(cls, data: str, *, media_type: str, detail: ImageDetail = "auto") -> Self:
        return cls(source_type="base64", data=data, media_type=media_type, detail=detail)

    @classmethod
    def from_file_id(cls, file_id: str, *, media_type: str | None = None, detail: ImageDetail = "auto") -> Self:
        return cls(source_type="file_id", data=file_id, media_type=media_type, detail=detail)


class AudioPart(_BinaryPart):
    """Audio in a message, for models that can hear or speak.

    Build one with ``from_file``, ``from_bytes`` or ``from_url``. The same part carries audio a model
    generates, with its ``transcript`` when the provider gives one.

    Attributes:
        format: ``"wav"``, ``"mp3"``... Taken from ``media_type`` when left out.
        transcript: The text of the audio, when known.

    Example:
        ```python
        import orqestra as oq

        voice_note = oq.AudioPart.from_file("question.wav")
        answer = oq.LLM("gemini:gemini-3.5-flash-lite").chat([oq.user("Answer this question:", voice_note)])
        ```
    """

    type: Literal["audio"] = "audio"
    source_type: BinarySourceType = "base64"
    format: str | None = None
    transcript: str | None = None

    @property
    def resolved_format(self) -> str | None:
        """``format`` if set, otherwise derived from ``media_type`` (``audio/mpeg`` -> ``mp3``)."""
        if self.format:
            return self.format

        sub = (self.media_type or "").split("/")[-1]

        return {"mpeg": "mp3", "x-wav": "wav", "wave": "wav"}.get(sub, sub) or None

    @classmethod
    def from_file(cls, file_path: str | Path, *, media_type: str | None = None, format: str | None = None) -> Self:
        encoded, resolved, filename = _read_file(file_path, media_type=media_type, family="audio", what="Audio")

        return cls(
            source_type="base64",
            data=encoded,
            media_type=resolved,
            format=format or Path(filename).suffix.lstrip(".").lower() or None,
        )

    @classmethod
    def from_bytes(cls, data: bytes, *, media_type: str | None = None, format: str | None = None) -> Self:
        return cls(
            source_type="base64",
            data=base64.b64encode(data).decode("ascii"),
            media_type=media_type,
            format=format,
        )

    @classmethod
    def from_url(cls, url: str, *, media_type: str | None = None) -> Self:
        return cls(source_type="url", data=url, media_type=media_type)


class VideoPart(_BinaryPart):
    """Video content for providers supporting multimodal video input."""

    type: Literal["video"] = "video"
    source_type: BinarySourceType = "url"

    @classmethod
    def from_url(cls, url: str, *, media_type: str | None = None) -> Self:
        return cls(source_type="url", data=url, media_type=media_type)

    @classmethod
    def from_file(cls, file_path: str | Path, *, media_type: str | None = None) -> Self:
        encoded, resolved, _ = _read_file(file_path, media_type=media_type, family="video", what="Video")

        return cls(source_type="base64", data=encoded, media_type=resolved)


class DocumentPart(_BinaryPart):
    """A document in a message (a PDF, or plain text), for models that read files.

    Build one with ``from_file``, ``from_bytes``, ``from_url``, ``from_text`` or ``from_file_id``. The model
    reads the whole document with the question. To search many documents and send only the passages that
    matter, use a knowledge base (``orqestra.knowledge``) instead.

    Attributes:
        filename: The file's name, shown to the model.
        title: A title, for providers that cite documents.
        enable_citations: Ask the provider to cite passages of the document, where it can (Anthropic).

    Example:
        ```python
        import orqestra as oq

        contract = oq.DocumentPart.from_file("contract.pdf")
        answer = oq.LLM("gemini:gemini-3.5-flash-lite").chat([oq.user("When does this contract end?", contract)])
        ```
    """

    type: Literal["document"] = "document"
    source_type: Literal["url", "base64", "file_id", "text"] = "base64"
    media_type: str | None = "application/pdf"
    filename: str | None = None
    title: str | None = None
    enable_citations: bool = False

    @model_validator(mode="before")
    @classmethod
    def _default_text_media_type(cls, values: Any) -> Any:
        if isinstance(values, Mapping) and values.get("source_type") == "text" and not values.get("media_type"):
            values = dict(values)
            values["media_type"] = "text/plain"

        return values

    @classmethod
    def from_file(
        cls,
        file_path: str | Path,
        *,
        media_type: str | None = None,
        title: str | None = None,
        enable_citations: bool = False,
    ) -> Self:
        encoded, resolved, filename = _read_file(file_path, media_type=media_type, family=None, what="Document")

        return cls(
            source_type="base64",
            data=encoded,
            media_type=resolved,
            filename=filename,
            title=title,
            enable_citations=enable_citations,
        )

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        *,
        media_type: str = "application/pdf",
        filename: str | None = None,
        title: str | None = None,
    ) -> Self:
        return cls(
            source_type="base64",
            data=base64.b64encode(data).decode("ascii"),
            media_type=media_type,
            filename=filename,
            title=title,
        )

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        media_type: str = "application/pdf",
        title: str | None = None,
        filename: str | None = None,
    ) -> Self:
        return cls(source_type="url", data=url, media_type=media_type, title=title, filename=filename)

    @classmethod
    def from_text(
        cls,
        text: str,
        *,
        title: str | None = None,
        filename: str | None = None,
        enable_citations: bool = False,
    ) -> Self:
        return cls(
            source_type="text",
            data=text,
            media_type="text/plain",
            title=title,
            filename=filename,
            enable_citations=enable_citations,
        )

    @classmethod
    def from_file_id(cls, file_id: str, *, media_type: str = "application/pdf", title: str | None = None) -> Self:
        return cls(source_type="file_id", data=file_id, media_type=media_type, title=title)


class ReasoningPart(_PartBase):
    """A reasoning / thinking block emitted by the model.

    Several providers require these blocks to be sent back verbatim on the next
    turn (Anthropic thinking signatures, Gemini thought signatures, OpenAI
    encrypted reasoning items). ``signature`` and ``data`` carry that opaque
    material; ``redacted`` marks blocks whose text is withheld. Never edit or
    drop them when continuing a tool-using turn.
    """

    type: Literal["reasoning"] = "reasoning"
    text: str | None = None
    signature: str | None = Field(default=None, repr=False)
    redacted: bool = False
    data: str | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def _has_content(self) -> Self:
        if self.text is None and self.data is None and self.signature is None:
            raise ValueError("A reasoning part needs text, data or a signature.")

        return self

    def describe(self) -> str | None:
        return "reasoning: redacted" if self.redacted else f"reasoning: {len(self.text or '')} chars"


class ProviderPart(_PartBase):
    """Opaque, provider-specific block that must be echoed back unchanged.

    The escape hatch for anything the neutral schema cannot represent but a
    provider requires on the next turn: Anthropic server-tool results (web
    search), Bedrock guard content, Gemini executable-code parts, OpenAI
    hosted-tool items, and so on. Adapters write blocks for their own
    ``provider`` and skip blocks that belong to other providers.
    """

    type: Literal["provider"] = "provider"
    provider: str
    kind: str
    data: dict[str, Any] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        """Always empty: only text and reasoning blocks carry text (lets ``part.text`` type-check on any block)."""
        return ""

    def describe(self) -> str | None:
        return f"provider block: {self.provider}/{self.kind}"


ContentPart = Annotated[
    TextPart | ImagePart | AudioPart | DocumentPart | VideoPart | ReasoningPart | ProviderPart,
    Field(discriminator="type"),
]
"""Any piece of message content, discriminated on ``type``."""

Block = ContentPart
"""Alias of ``ContentPart``."""

MessageContent = str | list[ContentPart]
"""What a message stores: a plain string or a list of parts."""

ContentItem = str | _PartBase | Mapping[str, Any]
"""One piece of content before normalisation: text, a part, or a part-shaped dict."""

ContentInput = ContentItem | Sequence[ContentItem]
"""Anything accepted as message content before normalisation."""

TOOL_RESULT_PARTS: tuple[type, ...] = (TextPart, ImagePart, DocumentPart, ProviderPart)
"""The parts a tool result (and therefore a ``ToolMessage``) may hold."""

# ---- block-named aliases (same classes) -----------------------------------
TextBlock = TextPart
ImageBlock = ImagePart
AudioBlock = AudioPart
VideoBlock = VideoPart
DocumentBlock = DocumentPart
ThinkingBlock = ReasoningPart
ProviderBlock = ProviderPart


# ============================================================================
# CONTENT COERCION
# ============================================================================


def _drop_none(values: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


# Provider block types that describe tool use. They are not message content:
# calls live in ``AIMessage.tool_calls`` and results in ``ToolMessage``.
_TOOL_BLOCK_TYPES = frozenset({"tool_use", "tool_result", "function_call", "function_call_output"})


def _part_for_mime(mime: str | None, **fields: Any) -> dict[str, Any]:
    """Pick image / audio / video / document from a MIME type."""
    family = (mime or "").split("/")[0]
    kind = family if family in {"image", "audio", "video"} else "document"

    return _drop_none({"type": kind, "media_type": mime, **fields})


def coerce_part(part: Any) -> Any:
    """Normalise one loosely-typed content part.

    Understands plain strings, Orqestra parts, and the common provider shapes:
    OpenAI (``input_text``, ``image_url``, ``input_audio``, ``file``,
    ``input_file``), Anthropic (``image`` / ``document`` with a ``source``,
    ``thinking``, ``redacted_thinking``) and Gemini (``{"text": ...}``,
    ``inline_data``, ``file_data``, ``thought`` parts).

    Tool-use blocks (``tool_use``, ``tool_result`` ...) are *not* content and
    are rejected: they belong in ``AIMessage.tool_calls`` / ``ToolMessage``,
    which provider adapters build.

    The return value is a part instance or a dict for pydantic to validate.
    """
    if isinstance(part, str):
        return {"type": "text", "text": part}

    if isinstance(part, _PartBase):
        return part

    if not isinstance(part, Mapping):
        raise TypeError(f"Unsupported content part type: {type(part).__name__}")

    payload = dict(part)
    kind = payload.get("type")

    if kind is None:
        if payload.get("thought") and "text" in payload:  # Gemini thought summary
            return _drop_none(
                {"type": "reasoning", "text": payload["text"], "signature": payload.get("thoughtSignature")}
            )

        if "text" in payload:
            return {"type": "text", "text": payload["text"]}

        inline = payload.get("inline_data") or payload.get("inlineData")

        if isinstance(inline, Mapping):
            return _part_for_mime(
                inline.get("mime_type") or inline.get("mimeType"),
                source_type="base64",
                data=inline.get("data"),
            )

        file_data = payload.get("file_data") or payload.get("fileData")

        if isinstance(file_data, Mapping):
            return _part_for_mime(
                file_data.get("mime_type") or file_data.get("mimeType"),
                source_type="url",
                data=file_data.get("file_uri") or file_data.get("fileUri"),
            )

        raise ValueError("Content part is missing a 'type'.")

    if kind in _TOOL_BLOCK_TYPES:
        raise ValueError(
            f"'{kind}' blocks are not message content. Put tool calls in "
            "AIMessage.tool_calls and tool results in ToolMessage."
        )

    if kind in {"input_text", "output_text"}:
        return {"type": "text", "text": payload.get("text", "")}

    if kind == "thinking":
        return _drop_none(
            {"type": "reasoning", "text": payload.get("thinking", ""), "signature": payload.get("signature")}
        )

    if kind == "redacted_thinking":
        return {"type": "reasoning", "redacted": True, "data": payload.get("data")}

    if kind in {"image_url", "input_image"}:
        spec = payload.get("image_url", payload.get("url"))
        detail = payload.get("detail", "auto")

        if isinstance(spec, Mapping):
            detail = spec.get("detail", detail)
            spec = spec.get("url")

        if not isinstance(spec, str):
            if payload.get("file_id"):  # Responses API: image by file id
                return {"type": "image", "source_type": "file_id", "data": payload["file_id"], "detail": detail}

            raise ValueError("Image part is missing a URL.")

        return {"type": "image", "source_type": "url", "data": spec, "detail": detail}

    if kind == "input_audio":
        audio = payload.get("input_audio") or {}

        return _drop_none(
            {"type": "audio", "source_type": "base64", "data": audio.get("data"), "format": audio.get("format")}
        )

    if kind in {"file", "input_file"}:  # OpenAI Chat / Responses file inputs
        nested = payload.get("file")
        file_spec: Mapping[str, Any] = nested if isinstance(nested, Mapping) else payload
        filename = file_spec.get("filename")

        if file_spec.get("file_id"):
            return _drop_none(
                {"type": "document", "source_type": "file_id", "data": file_spec["file_id"], "filename": filename}
            )

        if file_spec.get("file_url"):
            return _drop_none(
                {"type": "document", "source_type": "url", "data": file_spec["file_url"], "filename": filename}
            )

        if file_spec.get("file_data"):  # a data: URL, unpacked by the part itself
            return _drop_none({"type": "document", "data": file_spec["file_data"], "filename": filename})

        raise ValueError("File part needs file_id, file_url or file_data.")

    if kind in {"image", "document"} and isinstance(payload.get("source"), Mapping):
        source = payload["source"]
        source_kind = source.get("type")
        result: dict[str, Any] = {"type": kind}

        if source_kind == "base64":
            result.update(source_type="base64", data=source.get("data"), media_type=source.get("media_type"))
        elif source_kind == "url":
            result.update(source_type="url", data=source.get("url"))
        elif source_kind == "file":
            result.update(source_type="file_id", data=source.get("file_id"))
        elif source_kind == "text" and kind == "document":
            result.update(
                source_type="text", data=source.get("data"), media_type=source.get("media_type", "text/plain")
            )
        else:
            raise ValueError(f"Unsupported {kind} source type: {source_kind!r}.")

        if kind == "document" and "title" in payload:
            result["title"] = payload["title"]

        if "cache_control" in payload:
            result["cache_control"] = payload["cache_control"]

        return _drop_none(result)

    return payload


def normalise_content(content: Any) -> Any:
    """Coerce any supported content shape into ``str | list[part]``."""
    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, (_PartBase, Mapping)):
        return [coerce_part(content)]

    if isinstance(content, Sequence):
        return [coerce_part(part) for part in content]

    return content


# ============================================================================
# TOOL CALLS AND RESULTS
# ============================================================================


class ToolCall(_BlockModel):
    """Provider-neutral tool invocation emitted by an assistant.

    ``type`` distinguishes user-defined functions from MCP tools, custom tools
    and provider-hosted built-in tools (web search, code execution ...). If a
    provider omits the call id (Gemini, Ollama), a unique one is generated so
    tool results can always be paired with their calls.

    Models sometimes emit invalid argument JSON (a truncated stream, a
    hallucinated format). ``from_arguments`` records that instead of raising:
    ``arguments`` stays empty, ``raw_arguments`` keeps the original text and
    ``parse_error`` says what was wrong. Check ``arguments_valid`` before
    running a tool, and send ``parse_error`` back to the model (see
    ``ToolArgumentsError``) so it can repair the call.
    """

    id: str = Field(default_factory=lambda: new_call_id())
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    type: Literal["function", "mcp", "custom", "builtin"] = "function"
    raw_arguments: str | None = Field(default=None, repr=False)
    parse_error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    provider_data: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", mode="before")
    @classmethod
    def _ensure_id(cls, value: Any) -> Any:
        if value is None or (isinstance(value, str) and not value.strip()):
            return new_call_id()

        return value

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Tool name cannot be empty.")

        return value

    @property
    def arguments_valid(self) -> bool:
        """False when the model's argument JSON could not be parsed."""
        return self.parse_error is None

    @classmethod
    def from_arguments(
        cls,
        name: str,
        arguments: str | Mapping[str, Any] | None,
        *,
        id: str | None = None,
        strict: bool = False,
        **kwargs: Any,
    ) -> Self:
        """Build a call from a provider arguments value (usually a JSON string).

        With ``strict=False`` (what adapters want) invalid JSON is recorded in
        ``parse_error``; with ``strict=True`` it raises ``ValueError``.
        """
        if id:
            kwargs["id"] = id

        try:
            parsed = parse_tool_arguments(name, arguments)
        except ValueError as exc:
            if strict:
                raise

            raw = arguments if isinstance(arguments, str) else None

            return cls(name=name, raw_arguments=raw, parse_error=str(exc), **kwargs)

        return cls(name=name, arguments=parsed, **kwargs)

    def arguments_json(self) -> str:
        """Arguments serialised as the JSON string most APIs expect."""
        return json.dumps(self.arguments, ensure_ascii=False)

    def respond(self, value: Any, *, is_error: bool = False, max_chars: int | None = None) -> ToolMessage:
        """Build the ``ToolMessage`` that answers this call.

        Sets ``tool_call_id`` *and* ``name`` for you. Some providers (Gemini,
        Mistral) need the tool's name on the result, so always answer calls
        through this method (or ``ToolResult.to_message(name=...)``).
        """
        return ToolResult.from_value(self.id, value, is_error=is_error, max_chars=max_chars).to_message(
            name=self.name
        )


class ToolResult(_BlockModel):
    """Result returned after executing a tool call.

    Typically produced by a tool executor and converted with ``to_message()``
    before being appended to the conversation.
    """

    tool_call_id: str
    content: MessageContent = ""
    is_error: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tool_call_id")
    @classmethod
    def _validate_call_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("tool_call_id cannot be empty.")

        return value

    @field_validator("content", mode="before")
    @classmethod
    def _normalise(cls, value: Any) -> Any:
        return normalise_content(value)

    @field_validator("content")
    @classmethod
    def _check_parts(cls, value: MessageContent) -> MessageContent:
        # Fail here, not later in to_message(): a tool result can only hold
        # what a ToolMessage can hold.
        if isinstance(value, list):
            for part in value:
                if not isinstance(part, TOOL_RESULT_PARTS):
                    raise ValueError(f"A tool result cannot contain '{part.type}' content.")

        return value

    @classmethod
    def from_value(cls, tool_call_id: str, value: Any, *, max_chars: int | None = None, **kwargs: Any) -> Self:
        """Build a result from any Python value.

        Strings pass through. A content part (or a list of them) becomes the
        content directly. Everything else is JSON-encoded safely: pydantic
        models, dataclasses, enums, dates, decimals, paths, sets, non-string
        dict keys and circular references all work, and nothing raises.
        ``max_chars`` truncates oversized output with a visible marker.
        """
        if isinstance(value, _PartBase):
            content: Any = [value]
        elif isinstance(value, (list, tuple)) and value and all(isinstance(v, _PartBase) for v in value):
            content = list(value)
        else:
            content = to_json_text(value, max_chars=max_chars)

        return cls(tool_call_id=tool_call_id, content=content, **kwargs)

    @classmethod
    def error(cls, tool_call_id: str, message: str, **kwargs: Any) -> Self:
        """Build an error result (``is_error=True``)."""
        return cls(tool_call_id=tool_call_id, content=message, is_error=True, **kwargs)

    def to_message(self, *, name: str | None = None) -> ToolMessage:
        """Convert to the ``ToolMessage`` that goes into the conversation."""
        from .messages import ToolMessage

        return ToolMessage(
            self.content,
            tool_call_id=self.tool_call_id,
            is_error=self.is_error,
            name=name,
            metadata=self.metadata,
        )


ToolCallBlock = ToolCall
ToolResultBlock = ToolResult
