"""Tests for orqestra.core.blocks."""

from __future__ import annotations

import base64
import dataclasses
import datetime as dt
import enum
import json
import pickle
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import BaseModel

from orqestra.core.blocks import (
    AudioPart,
    DocumentPart,
    ImageBlock,
    ImagePart,
    ProviderPart,
    ReasoningPart,
    TextBlock,
    TextPart,
    ThinkingBlock,
    ToolCall,
    ToolResult,
    VideoPart,
    coerce_part,
    normalise_content,
    parse_data_url,
    parse_tool_arguments,
    to_json_text,
)
from orqestra.core.errors import InvalidMessageError

PNG = base64.b64encode(b"\x89PNG fake bytes").decode()


def test_block_aliases_are_same_classes():
    assert TextBlock is TextPart and ImageBlock is ImagePart and ThinkingBlock is ReasoningPart


def test_data_url_unpacked_and_validated():
    img = ImagePart(data=f"data:image/png;base64,{PNG}")
    assert img.source_type == "base64" and img.media_type == "image/png" and img.data == PNG
    assert img.to_url() == f"data:image/png;base64,{PNG}"
    assert img.to_bytes() == b"\x89PNG fake bytes"
    assert img.size_bytes == len(b"\x89PNG fake bytes")


def test_percent_encoded_data_url():
    media, payload = parse_data_url("data:text/plain,hello%20world")
    assert media == "text/plain" and base64.b64decode(payload) == b"hello world"
    with pytest.raises(ValueError):
        parse_data_url("not a data url")


def test_invalid_base64_raises_invalid_message_error():
    with pytest.raises(InvalidMessageError, match="base64"):
        ImagePart(source_type="base64", data="!!not base64!!")


def test_missing_padding_is_tolerated():
    data = base64.b64encode(b"abcd").decode().rstrip("=")
    assert ImagePart.from_base64(data, media_type="image/png").to_bytes() == b"abcd"


def test_empty_data_rejected():
    with pytest.raises(InvalidMessageError):
        ImagePart.from_url("  ")


def test_repr_hides_payload_and_describe_is_safe():
    big = ImagePart.from_bytes(b"x" * 2_000_000, media_type="image/png")
    assert len(repr(big)) < 500
    described = big.describe()
    assert described and "KB" in described and big.data and big.data not in described
    assert ImagePart.from_url("https://a/b.png").describe() == "image: https://a/b.png"
    assert TextPart(text="hi").describe() is None


def test_from_file(tmp_path: Path):
    p = tmp_path / "a.png"
    p.write_bytes(b"123")
    assert ImagePart.from_file(p).media_type == "image/png"
    with pytest.raises(FileNotFoundError):
        ImagePart.from_file(tmp_path / "missing.png")
    q = tmp_path / "a.unknownext"
    q.write_bytes(b"1")
    with pytest.raises(ValueError, match="media type"):
        ImagePart.from_file(q)
    assert AudioPart.from_bytes(b"abc", media_type="audio/mpeg").resolved_format == "mp3"
    assert VideoPart.from_url("https://v/x.mp4").source_type == "url"


def test_document_text_source():
    d = DocumentPart.from_text("hello", title="t")
    assert d.source_type == "text" and d.media_type == "text/plain"  # not base64-validated
    assert DocumentPart(source_type="text", data="x y z").media_type == "text/plain"


def test_reasoning_needs_content():
    with pytest.raises(InvalidMessageError):
        ReasoningPart()
    assert ReasoningPart(signature="sig").describe() == "reasoning: 0 chars"
    assert ReasoningPart(redacted=True, data="abc").describe() == "reasoning: redacted"
    assert "sig" not in repr(ReasoningPart(text="t", signature="sig"))


def test_unknown_field_rejected_as_invalid_message():
    with pytest.raises(InvalidMessageError):
        TextPart(text="x", bogus=1)  # type: ignore[call-arg]


def test_evolve_is_validated():
    t = TextPart(text="a")
    assert t.evolve(text="b").text == "b"
    with pytest.raises(InvalidMessageError):
        t.evolve(text=123)
    with pytest.raises(InvalidMessageError):
        t.model_copy(update={"text": 123})


# ---------------------------------------------------------------- coercion
@pytest.mark.parametrize(
    "raw,expected_type",
    [
        ("hi", TextPart),
        ({"type": "input_text", "text": "x"}, TextPart),
        ({"text": "x"}, TextPart),
        ({"type": "image_url", "image_url": {"url": "https://a/b.png", "detail": "high"}}, ImagePart),
        ({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}}, ImagePart),
        ({"type": "document", "source": {"type": "text", "data": "doc"}, "title": "T"}, DocumentPart),
        ({"type": "input_audio", "input_audio": {"data": PNG, "format": "wav"}}, AudioPart),
        ({"type": "thinking", "thinking": "hmm", "signature": "s"}, ReasoningPart),
        ({"type": "redacted_thinking", "data": "zzz"}, ReasoningPart),
        ({"thought": True, "text": "thinking"}, ReasoningPart),
        ({"inline_data": {"mime_type": "image/png", "data": PNG}}, ImagePart),
        ({"file_data": {"mime_type": "video/mp4", "file_uri": "gs://b/v.mp4"}}, VideoPart),
        ({"type": "file", "file": {"file_id": "file-1", "filename": "a.pdf"}}, DocumentPart),
        ({"type": "input_file", "file_url": "https://a/b.pdf"}, DocumentPart),
        ({"type": "input_image", "file_id": "file-9"}, ImagePart),
    ],
)
def test_coerce_part_shapes(raw, expected_type):
    from orqestra.core.messages import AIMessage, HumanMessage

    out = normalise_content([raw])[0]
    holder = AIMessage if expected_type is ReasoningPart else HumanMessage
    assert isinstance(holder([raw]).parts[0], expected_type)
    assert out is not None


@pytest.mark.parametrize("bad", [{"type": "tool_use", "id": "x"}, {"type": "function_call_output"}, {"foo": 1}, 5])
def test_coerce_part_rejects(bad):
    with pytest.raises((ValueError, TypeError)):
        coerce_part(bad)


# ---------------------------------------------------------------- tool calls
def test_tool_call_defaults_and_id():
    c = ToolCall(name="  f ")
    assert c.name == "f" and c.id.startswith("call_") and c.arguments_valid
    assert ToolCall(name="f", id="").id.startswith("call_")
    with pytest.raises(InvalidMessageError):
        ToolCall(name="  ")


def test_tool_call_from_arguments_records_parse_error():
    bad = ToolCall.from_arguments("f", '{"a": ')
    assert not bad.arguments_valid and bad.raw_arguments == '{"a": ' and bad.arguments == {}
    with pytest.raises(ValueError):
        ToolCall.from_arguments("f", "[1]", strict=True)
    assert ToolCall.from_arguments("f", "").arguments == {}
    assert ToolCall.from_arguments("f", "null").arguments == {}
    assert ToolCall.from_arguments("f", {"a": 1}, id="x").id == "x"
    assert ToolCall(name="f", arguments={"a": "é"}).arguments_json() == '{"a": "é"}'


def test_parse_tool_arguments_type_error():
    with pytest.raises(TypeError):
        parse_tool_arguments("f", 5)


# ---------------------------------------------------------------- tool results
class Color(enum.Enum):
    RED = "red"


class M(BaseModel):
    when: dt.date
    price: Decimal


@dataclasses.dataclass
class D:
    a: int
    p: Path


def test_to_json_text_never_raises():
    cyc: list = []
    cyc.append(cyc)
    assert to_json_text("raw") == "raw"
    assert to_json_text({("a", 1): 1}) == '{"(\'a\', 1)": 1}'
    assert "circular" in to_json_text(cyc)
    assert to_json_text(M(when=dt.date(2026, 1, 2), price=Decimal("1.50"))) == '{"when": "2026-01-02", "price": "1.50"}'
    assert to_json_text(D(1, Path("/x"))) == json.dumps({"a": 1, "p": str(Path("/x"))})  # "\\x" on Windows
    assert to_json_text({Color.RED, }) == '["red"]'
    assert to_json_text({"n": float("nan"), "b": b"abc"}) == '{"n": "nan", "b": "<3 bytes>"}'
    assert to_json_text(object()).startswith('"<object')
    assert to_json_text("x" * 50, max_chars=10) == "x" * 10 + "... [truncated 40 chars]"
    assert to_json_text({"k": "x" * 50}, max_chars=10).endswith("chars]")


def test_tool_result_from_value_and_parts():
    r = ToolResult.from_value("c1", {"ok": True})
    assert r.content == '{"ok": true}' and not r.is_error
    img = ImagePart.from_url("https://a/b.png")
    assert ToolResult.from_value("c1", img).content == [img]
    assert ToolResult.from_value("c1", [img, img]).content == [img, img]
    assert ToolResult.error("c1", "boom").is_error
    with pytest.raises(InvalidMessageError):
        ToolResult(tool_call_id="c1", content=[AudioPart.from_bytes(b"1")])
    with pytest.raises(InvalidMessageError):
        ToolResult(tool_call_id=" ", content="x")


def test_picklable():
    for obj in (TextPart(text="x"), ImagePart.from_url("https://a/b"), ToolCall(name="f"), ToolResult(tool_call_id="c", content="x")):
        assert pickle.loads(pickle.dumps(obj)) == obj


def test_provider_part_roundtrip():
    p = ProviderPart(provider="anthropic", kind="web_search_tool_result", data={"a": None, "metadata": {}})
    assert ProviderPart.from_dict(p.to_dict()) == p
    assert p.describe() == "provider block: anthropic/web_search_tool_result"