"""Tests for orqestra.core.usage."""

from __future__ import annotations

import pytest

from orqestra.core import InvalidResponseError, Usage  # noqa: F401  (import check)


def test_total_is_derived():
    u = Usage(input_tokens=10, output_tokens=5)
    assert u.total_tokens == 15 and not u.is_empty and Usage().is_empty


def test_openai_chat_includes_cached_and_reasoning():
    u = Usage.from_provider(
        {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140,
         "prompt_tokens_details": {"cached_tokens": 60, "audio_tokens": 3},
         "completion_tokens_details": {"reasoning_tokens": 25}},
        provider="openai",
    )
    assert (u.input_tokens, u.output_tokens, u.total_tokens) == (100, 40, 140)
    assert (u.cached_input_tokens, u.reasoning_tokens, u.input_audio_tokens) == (60, 25, 3)
    assert u.uncached_input_tokens == 40 and u.text_output_tokens == 15 and u.cache_hit_ratio == 0.6


def test_openai_responses_api_shape_and_deepseek_cache():
    u = Usage.from_provider({"input_tokens": 7, "output_tokens": 3, "input_tokens_details": {"cached_tokens": 2},
                             "output_tokens_details": {"reasoning_tokens": 1}})
    assert (u.input_tokens, u.cached_input_tokens, u.reasoning_tokens) == (7, 2, 1)
    assert Usage.from_provider({"prompt_tokens": 9, "completion_tokens": 1, "prompt_cache_hit_tokens": 4}).cached_input_tokens == 4


def test_anthropic_input_includes_cache_reads_and_writes():
    raw = {"input_tokens": 20, "output_tokens": 8, "cache_read_input_tokens": 50, "cache_creation_input_tokens": 30}
    u = Usage.from_provider(raw)  # auto-detected
    assert u.input_tokens == 100 and u.cached_input_tokens == 50 and u.cache_write_tokens == 30 and u.total_tokens == 108
    ttl = Usage.from_provider({"input_tokens": 1, "output_tokens": 1, "cache_creation": {"ephemeral_5m_input_tokens": 4, "ephemeral_1h_input_tokens": 6}}, provider="anthropic")
    assert ttl.cache_write_tokens == 10 and ttl.input_tokens == 11


def test_gemini_adds_thoughts_to_output():
    u = Usage.from_provider({"promptTokenCount": 30, "candidatesTokenCount": 10, "thoughtsTokenCount": 15,
                             "cachedContentTokenCount": 12, "totalTokenCount": 55})
    assert u.input_tokens == 30 and u.output_tokens == 25 and u.reasoning_tokens == 15 and u.cached_input_tokens == 12
    snake = Usage.from_provider({"prompt_token_count": 4, "candidates_token_count": 2}, provider="gemini")
    assert (snake.input_tokens, snake.output_tokens) == (4, 2)


def test_bedrock_cohere_ollama():
    b = Usage.from_provider({"inputTokens": 10, "outputTokens": 5, "cacheReadInputTokens": 3, "cacheWriteInputTokens": 2})
    assert b.input_tokens == 15 and b.cached_input_tokens == 3 and b.cache_write_tokens == 2
    c = Usage.from_provider({"billed_units": {"input_tokens": 6, "output_tokens": 2}})
    assert (c.input_tokens, c.output_tokens) == (6, 2)
    o = Usage.from_provider({"prompt_eval_count": 11, "eval_count": 4})
    assert (o.input_tokens, o.output_tokens) == (11, 4)


@pytest.mark.parametrize("junk", [None, {}, [], "x", {"prompt_tokens": None, "completion_tokens": "7", "total_tokens": -5},
                                  {"prompt_tokens": True}])
def test_never_raises_on_junk(junk):
    u = Usage.from_provider(junk)
    assert u.input_tokens >= 0 and u.output_tokens >= 0 and u.total_tokens >= 0


def test_string_numbers_and_negatives_are_clamped():
    u = Usage.from_provider({"prompt_tokens": "12", "completion_tokens": -3})
    assert (u.input_tokens, u.output_tokens) == (12, 0)


def test_addition_and_sum():
    a = Usage(input_tokens=10, output_tokens=5, cost_usd=0.01, cached_input_tokens=4)
    b = Usage(input_tokens=1, output_tokens=2)
    total = a + b
    assert (total.input_tokens, total.output_tokens, total.total_tokens, total.cached_input_tokens) == (11, 7, 18, 4)
    assert total.cost_usd == 0.01  # unknown cost does not erase a known one
    assert (b + b).cost_usd is None
    assert Usage.sum([a, b, b]).input_tokens == 12 and Usage.sum([]).is_empty
    total = sum([a, b])
    assert isinstance(total, Usage) and total.input_tokens == 11
    assert a.__add__(5) is NotImplemented


def test_coerce_and_with_cost():
    assert Usage.coerce(None).is_empty
    u = Usage(input_tokens=1)
    assert Usage.coerce(u) is u
    assert Usage.coerce({"prompt_tokens": 3}).input_tokens == 3
    assert u.with_cost(0.5).cost_usd == 0.5 and u.cost_usd is None


def test_keeps_raw_payload_and_is_frozen():
    u = Usage.from_provider({"prompt_tokens": 1, "weird": {"x": 1}})
    assert u.provider_data["weird"] == {"x": 1}
    with pytest.raises(Exception):
        u.input_tokens = 5
    with pytest.raises(Exception):
        Usage(input_tokens=-1)


def test_coerce_keeps_own_dict_format_lossless():
    u = Usage.from_provider({"input_tokens": 20, "output_tokens": 8, "cache_read_input_tokens": 50}).with_cost(0.1)
    assert Usage.coerce(u.to_dict(mode="json")) == u