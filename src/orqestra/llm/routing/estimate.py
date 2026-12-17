# src/orqestra/llm/routing/estimate.py
"""What a request will cost, estimated *before* it is sent.

Routing needs a number to compare models and to enforce ``max_cost_per_request``, long before any
provider has counted a token. This module produces that number, and says plainly how it was reached.

>>> estimate_request(request, price, capabilities).cost_usd
0.0031

How it is worked out
--------------------
* **Input tokens** are *approximated* from the size of the request: text at 3 characters per token (more
  tokens than the usual 4, so the estimate errs high), a small fixed overhead per message, the tool
  definitions, the structured-output schema, and a flat allowance per image, audio, video or document.
  It is a planning figure, not a tokenizer: real counts differ by a few percent for English and more for
  code, other scripts and media.
* **Output tokens** are the worst case: ``max_tokens`` when the request sets one, else the model's own
  maximum output, else ``DEFAULT_OUTPUT_TOKENS`` (and ``output_assumed`` is true, so a trace can say so).
* **Cost** is the model's ``Price`` applied to those numbers with *no* cache discount (a cache that is warm
  cannot be known beforehand), so it is an upper bound on what the call will bill. It is ``None`` when the
  model has no price, or the prompt is beyond the sizes the price table covers: unknown, never guessed.

The real cost arrives with the response (``usage.cost_usd``). A trace should show both.
"""

from __future__ import annotations

import json
import math

from orqestra.core.blocks import (
    AudioPart,
    DocumentPart,
    ImagePart,
    ReasoningPart,
    TextPart,
    VideoPart,
)
from orqestra.core.messages import AIMessage, Message
from orqestra.core.models import OrqestraModel
from orqestra.core.types import ChatRequest, ModelCapabilities
from orqestra.llm.pricing import Price

__all__ = [
    "CHARS_PER_TOKEN",
    "DEFAULT_OUTPUT_TOKENS",
    "Estimate",
    "estimate_input_tokens",
    "estimate_output_tokens",
    "estimate_request",
]

CHARS_PER_TOKEN = 3.0
"""Characters per token. Real English averages about 4; 3 keeps the estimate on the high side."""

MESSAGE_OVERHEAD_TOKENS = 4
"""Role markers and separators around each message."""

IMAGE_TOKENS = 1_500
AUDIO_TOKENS = 2_000
VIDEO_TOKENS = 4_000
DOCUMENT_TOKENS = 3_000
"""Flat allowances for media, whose real token cost depends on size and provider. Deliberately generous."""

DEFAULT_OUTPUT_TOKENS = 4_096
"""Assumed output size when neither the request nor the model sets a limit."""


class Estimate(OrqestraModel):
    """A pre-call estimate for one request on one model.

    Attributes:
        input_tokens: Approximate prompt size (see the module notes).
        output_tokens: Worst-case output size.
        output_assumed: ``output_tokens`` is the default, because nothing set a limit.
        cost_usd: Upper-bound cost with no cache discount, or ``None`` when it cannot be priced.
    """

    input_tokens: int
    output_tokens: int
    output_assumed: bool = False
    cost_usd: float | None = None

    @property
    def priced(self) -> bool:
        """True when ``cost_usd`` is a number."""
        return self.cost_usd is not None


def _chars_to_tokens(chars: int) -> int:
    return math.ceil(chars / CHARS_PER_TOKEN)


def _message_tokens(message: Message) -> int:
    chars = 0
    extra = MESSAGE_OVERHEAD_TOKENS

    for part in message.parts:
        if isinstance(part, (TextPart, ReasoningPart)):
            chars += len(part.text or "")
        elif isinstance(part, ImagePart):
            extra += IMAGE_TOKENS
        elif isinstance(part, AudioPart):
            extra += AUDIO_TOKENS
        elif isinstance(part, VideoPart):
            extra += VIDEO_TOKENS
        elif isinstance(part, DocumentPart):
            extra += DOCUMENT_TOKENS

    if isinstance(message, AIMessage):
        for call in message.tool_calls:
            chars += len(call.name) + len(json.dumps(call.arguments, default=str))

    return _chars_to_tokens(chars) + extra


def estimate_input_tokens(request: ChatRequest) -> int:
    """Approximate prompt size in tokens for ``request`` (messages, tool definitions, response schema).

    >>> estimate_input_tokens(ChatRequest(messages="hello"))
    6
    """
    total = sum(_message_tokens(message) for message in request.messages)
    chars = 0

    for tool in request.tools:
        chars += (
            len(tool.name)
            + len(tool.description)
            + len(json.dumps(tool.parameters, default=str))
        )

    schema = request.response_format.json_schema

    if schema is not None:
        chars += len(json.dumps(schema, default=str))

    return total + _chars_to_tokens(chars)


def estimate_output_tokens(
    request: ChatRequest,
    capabilities: ModelCapabilities | None = None,
    *,
    default: int = DEFAULT_OUTPUT_TOKENS,
) -> tuple[int, bool]:
    """Worst-case output tokens, and whether that number was assumed.

    ``max_tokens`` on the request wins; then the model's maximum output; then ``default``.
    """
    if request.max_tokens is not None:
        return request.max_tokens, False

    if capabilities is not None and capabilities.max_output_tokens is not None:
        return capabilities.max_output_tokens, False

    return default, True


def estimate_request(
    request: ChatRequest,
    price: Price | None,
    capabilities: ModelCapabilities | None = None,
) -> Estimate:
    """Estimate ``request`` on a model with ``price`` and ``capabilities`` (either may be unknown).

    The cost is ``None`` when ``price`` is ``None`` or the prompt exceeds the sizes the price covers.
    """
    input_tokens = estimate_input_tokens(request)
    output_tokens, assumed = estimate_output_tokens(request, capabilities)
    cost = None if price is None else price.estimate(input_tokens, output_tokens)

    return Estimate(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        output_assumed=assumed,
        cost_usd=cost,
    )
