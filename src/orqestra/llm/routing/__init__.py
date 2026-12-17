# src/orqestra/llm/routing/__init__.py
"""Routing: estimate a request, order the models, remember which ones are failing."""

from orqestra.core.settings import FallbackSettings, RoutingSettings
from orqestra.llm.routing.estimate import (
    CHARS_PER_TOKEN,
    DEFAULT_OUTPUT_TOKENS,
    Estimate,
    estimate_input_tokens,
    estimate_output_tokens,
    estimate_request,
)
from orqestra.llm.routing.health import HealthSnapshot, HealthTracker
from orqestra.llm.routing.strategies import (
    Candidate,
    Plan,
    order_candidates,
    plan_chain,
)

Routing = RoutingSettings
Fallback = FallbackSettings

__all__ = [
    "CHARS_PER_TOKEN",
    "DEFAULT_OUTPUT_TOKENS",
    "Candidate",
    "Estimate",
    "Fallback",
    "HealthSnapshot",
    "HealthTracker",
    "Plan",
    "Routing",
    "estimate_input_tokens",
    "estimate_output_tokens",
    "estimate_request",
    "order_candidates",
    "plan_chain",
]
