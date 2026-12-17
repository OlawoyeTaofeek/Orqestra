# src/orqestra/llm/listing.py
"""What a provider says it can serve right now: ``await provider.alist_models()``.

A hand-kept catalog (``models.json``) is always behind. Services such as Hugging Face's
Inference Providers publish a live list with the price, context length and tool support of
each backend that serves a model; this module holds that list in typed form.

Every field except ``id`` is optional: a service omits what it does not know, and a missing
value stays ``None``. It is never turned into 0 or ``False``.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from orqestra.core.models import OrqestraModel
from orqestra.llm.pricing import Price

__all__ = ["ModelListing", "ProviderOffer"]


class ProviderOffer(OrqestraModel):
    """One backend that serves a model (Hugging Face lists several per model)."""

    provider: str
    status: str | None = None  # "live" or "error" on Hugging Face
    context_length: int | None = None
    input_price: float | None = None  # USD per million tokens
    output_price: float | None = None
    supports_tools: bool | None = None
    supports_structured_output: bool | None = None
    first_token_latency_ms: float | None = None
    throughput: float | None = None  # output tokens per second
    is_free: bool | None = None
    is_model_author: bool | None = None

    @property
    def live(self) -> bool:
        return self.status in (None, "live")

    @property
    def priced(self) -> bool:
        return self.input_price is not None and self.output_price is not None


class ModelListing(OrqestraModel):
    """One model in a provider's live list."""

    id: str
    name: str | None = None
    kind: str | None = None  # "chat", "image", "embedding", "rerank", "moderation" ... when the service says
    owned_by: str | None = None
    created: int | None = None
    context_length: int | None = None
    max_output_tokens: int | None = None
    input_price: float | None = None  # USD per million tokens; None when the service gives none (never 0 by default)
    output_price: float | None = None
    cached_input_price: float | None = None
    supported_parameters: tuple[str, ...] = ()
    input_modalities: tuple[str, ...] = ()
    output_modalities: tuple[str, ...] = ()
    offers: tuple[ProviderOffer, ...] = ()
    raw: dict[str, Any] = Field(default_factory=dict, repr=False)  # the entry exactly as the service sent it

    def to_price(self) -> Price | None:
        """This model's own price as a ``Price``, or ``None`` when the service gave no input and output price."""
        if self.input_price is None or self.output_price is None:
            return None

        return Price(input=self.input_price, output=self.output_price, cached_input=self.cached_input_price)

    def choose(self, policy: str | None = None) -> ProviderOffer | None:
        """The offer a routing policy would pick: ``"fastest"`` (the default), ``"cheapest"``, or a provider name.

        Returns ``None`` when the policy cannot be decided from the list (``"preferred"`` depends on
        your account settings, and an unknown name or a missing figure gives nothing to compare).
        """
        live = [offer for offer in self.offers if offer.live]
        policy = policy or "fastest"

        if policy == "fastest":
            measured = [offer for offer in live if offer.throughput is not None]

            return max(measured, key=lambda o: o.throughput or 0.0) if measured else None

        if policy == "cheapest":
            priced = [offer for offer in live if offer.priced]

            return min(priced, key=lambda o: o.output_price or 0.0) if priced else None

        if policy == "preferred":
            return None

        return next((offer for offer in self.offers if offer.provider == policy), None)

    def highest_price(self) -> ProviderOffer | None:
        """The most expensive live priced offer: a cost that is never below what any backend could bill."""
        priced = [offer for offer in self.offers if offer.live and offer.priced]

        return max(priced, key=lambda o: (o.output_price or 0.0, o.input_price or 0.0)) if priced else None
