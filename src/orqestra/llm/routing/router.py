# src/orqestra/llm/routing/router.py
"""Turn the configured models into the chain one request may try, and say why.

>>> plan = Router(routing, fallback, health).plan(entries)
>>> [e.id for e in plan.chain], plan.decision.reason

The client builds one ``Entry`` per configured model (its resolved ``Target`` and the request as it would
be sent to it, or the error that stopped it being built). ``Router.plan`` then:

1. drops entries that cannot be used, with a reason each: not buildable (missing key, library not
   installed), lacking a capability the request needs, cooling down after a failure, over the cost cap;
2. orders what is left with ``strategies.plan_chain`` (strategy for the first model, fallback order for
   the rest, ``max_models``);
3. returns the chain and a ``RoutingDecision``: every candidate, its estimate, its position or the reason
   it was skipped, and one sentence on why the first model came first. That record goes on the response
   and into an event, which is how a trace answers "why this model?".

If every model is cooling down, the cooldown is ignored for this request (trying is better than failing).
With a single configured model the capability filter is not applied: the request goes to it and the client
raises the precise error if it cannot serve it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from orqestra.core.errors import RoutingError
from orqestra.core.settings import FallbackSettings, RoutingSettings
from orqestra.core.types import ChatRequest, RoutingCandidate, RoutingDecision
from orqestra.llm.routing.estimate import Estimate, estimate_request
from orqestra.llm.routing.fallback import describe_skips
from orqestra.llm.routing.health import HealthTracker
from orqestra.llm.routing.strategies import Candidate, Plan, plan_chain
from orqestra.llm.routing.target import Target

__all__ = ["Entry", "RoutedPlan", "Router"]

_COOLING = "cooling down"


@dataclass(slots=True)
class Entry:
    """One configured model as the router sees it.

    ``target`` and ``request`` are set when the model could be built; otherwise ``error`` says why not.
    """

    id: str
    primary: bool = True
    target: Target | None = None
    request: ChatRequest | None = None
    error: Exception | None = None


@dataclass(slots=True)
class RoutedPlan:
    """The chain to try (in order) and the record of how it was decided."""

    chain: list[Entry]
    decision: RoutingDecision


class Router:
    """Plans one request. Holds no per-request state, so one instance serves every call."""

    def __init__(
        self,
        routing: RoutingSettings,
        fallback: FallbackSettings,
        health: HealthTracker,
    ) -> None:
        self.routing = routing
        self.fallback = fallback
        self.health = health

    # ------------------------------------------------------------------ plans
    def single(self, entry: Entry) -> RoutedPlan:
        """A plan for a model chosen explicitly (``LLM("x")`` or ``chat(model="x")``): no filtering, no fallback."""
        if entry.error is not None:
            raise entry.error

        candidate = self._candidate(
            entry, filter_capabilities=False, use_cooldown=False
        )
        decision = self._decision(
            [entry],
            [candidate],
            [candidate],
            [],
            strategy="explicit",
            reason="model chosen explicitly",
        )

        return RoutedPlan([entry], decision)

    def plan(self, entries: Sequence[Entry]) -> RoutedPlan:
        """The chain for these models under the routing and fallback settings.

        Raises:
            Exception: The single configured model could not be built: its own error, unchanged.
            RoutingError: Nothing is usable; the message lists every model and why it was skipped.
        """
        if not entries:
            raise RoutingError(
                "No models are configured to route the request to.",
                strategy=self.routing.strategy,
            )

        multiple = len(entries) > 1
        by_id = {entry.id: entry for entry in entries}
        notes: list[str] = []
        plan = self._chain(entries, multiple, use_cooldown=True)

        if not plan[0].chain:
            cooling = [
                c for c in plan[0].skipped if (c.skip or "").startswith(_COOLING)
            ]

            if cooling:
                plan = self._chain(entries, multiple, use_cooldown=False)
                notes.append(
                    "every usable model was cooling down, so the cooldown was ignored"
                )

        result, candidates = plan

        if not result.chain:
            if not multiple and entries[0].error is not None:
                raise entries[0].error

            reasons = [(c.id, c.skip or "not usable") for c in result.skipped]

            raise RoutingError(
                f"No model can handle this request. {describe_skips(reasons)}",
                strategy=self.routing.strategy,
            )

        chain = [by_id[c.id] for c in result.chain]
        order = self.fallback.order
        reason = self._reason(result.chain, result.skipped, len(entries))

        if notes:
            reason = f"{reason} ({'; '.join(notes)})"

        decision = self._decision(
            list(entries),
            candidates,
            list(result.chain),
            list(result.skipped),
            strategy=self.routing.strategy,
            reason=reason,
            fallback_order=order
            if isinstance(order, str)
            else "list: " + ", ".join(order),
            max_cost=self.routing.max_cost_per_request,
        )

        return RoutedPlan(chain, decision)

    # --------------------------------------------------------------- internals
    def _chain(
        self, entries: Sequence[Entry], multiple: bool, *, use_cooldown: bool
    ) -> tuple[Plan, list[Candidate]]:
        candidates = [
            self._candidate(
                e,
                filter_capabilities=multiple
                and self.routing.filter.capabilities == "auto",
                use_cooldown=use_cooldown,
            )
            for e in entries
        ]
        primary = [c for c, e in zip(candidates, entries, strict=True) if e.primary]
        others = [c for c, e in zip(candidates, entries, strict=True) if not e.primary]
        plan = plan_chain(
            primary,
            others,
            strategy=self.routing.strategy,
            fallback_order=self.fallback.order,
            max_cost=self.routing.max_cost_per_request,
            max_models=self.fallback.max_models,
            fallback_enabled=self.fallback.enabled,
        )

        return plan, candidates

    def _candidate(
        self, entry: Entry, *, filter_capabilities: bool, use_cooldown: bool
    ) -> Candidate:
        if entry.error is not None or entry.target is None or entry.request is None:
            return Candidate(
                id=entry.id,
                skip=f"unavailable: {entry.error}"
                if entry.error is not None
                else "unavailable",
            )

        target, request = entry.target, entry.request
        estimate = estimate_request(request, target.price, target.capabilities)

        if filter_capabilities:
            problems = target.capabilities.problems(request)

            if problems:
                return Candidate(
                    id=entry.id, estimate=estimate, skip=f"lacks {', '.join(problems)}"
                )

        if use_cooldown and not self.health.is_available(entry.id):
            left = self.health.cooldown_remaining(entry.id)
            last = self.health.snapshot(entry.id).last_error_type or "an error"

            return Candidate(
                id=entry.id,
                estimate=estimate,
                skip=f"{_COOLING} for {left:.0f}s after {last}",
            )

        return Candidate(id=entry.id, estimate=estimate)

    def _reason(
        self, chain: Sequence[Candidate], skipped: Sequence[Candidate], total: int
    ) -> str:
        first = chain[0]

        if total == 1:
            return "only model configured"

        dropped = [
            c
            for c in skipped
            if c.skip
            and not c.skip.startswith(
                ("beyond", "not in the explicit", "fallback is disabled")
            )
        ]
        suffix = f"; skipped {', '.join(c.id for c in dropped)}" if dropped else ""

        if self.routing.strategy == "cost" and first.cost is not None:
            rivals = [c.cost for c in chain[1:] if c.cost is not None]
            more = f" (next cheapest ${min(rivals):.6f})" if rivals else ""

            return f"cost: cheapest estimate ${first.cost:.6f}{more}{suffix}"

        if self.routing.strategy == "cost":
            return (
                f"cost: no usable model has a price, so declared order was kept{suffix}"
            )

        return f"priority: first usable model in declared order{suffix}"

    @staticmethod
    def _decision(
        entries: Sequence[Entry],
        candidates: Sequence[Candidate],
        chain: Sequence[Candidate],
        skipped: Sequence[Candidate],
        *,
        strategy: str,
        reason: str,
        fallback_order: str = "priority",
        max_cost: float | None = None,
    ) -> RoutingDecision:
        position = {c.id: i for i, c in enumerate(chain, start=1)}
        skip_reason = {c.id: c.skip for c in skipped}
        records: list[RoutingCandidate] = []

        for entry, candidate in zip(entries, candidates, strict=True):
            estimate: Estimate | None = candidate.estimate
            target = entry.target
            records.append(
                RoutingCandidate(
                    id=entry.id,
                    provider=target.provider_name if target else None,
                    model=target.model if target else None,
                    role="primary" if entry.primary else "fallback",
                    estimated_cost_usd=estimate.cost_usd if estimate else None,
                    estimated_input_tokens=estimate.input_tokens if estimate else None,
                    estimated_output_tokens=estimate.output_tokens
                    if estimate
                    else None,
                    output_assumed=estimate.output_assumed if estimate else False,
                    position=position.get(entry.id),
                    skipped=skip_reason.get(entry.id) or candidate.skip,
                )
            )

        return RoutingDecision(
            strategy=strategy,
            fallback_order=fallback_order,
            max_cost_usd=max_cost,
            chain=[c.id for c in chain],
            chosen=chain[0].id if chain else None,
            reason=reason,
            candidates=records,
        )
