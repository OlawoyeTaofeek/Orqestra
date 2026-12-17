# src/orqestra/llm/routing/strategies.py
"""Deciding which models to try, and in what order.

Pure functions over ``Candidate`` records: no clients, no network, no clock. The router builds one
``Candidate`` per configured model (with its pre-call ``Estimate``, and a ``skip`` reason if it already
cannot be used: missing key, lacking a capability, in cooldown) and ``plan_chain`` turns them into the
ordered list of models a request may try.

>>> plan = plan_chain(primary, others, strategy="cost", fallback_order="priority", max_cost=0.01)
>>> [c.id for c in plan.chain], {c.id: c.skip for c in plan.skipped}

The rules, in order
-------------------
1. A candidate with a ``skip`` reason is out, and the reason is kept for the trace.
2. ``max_cost`` (USD): a candidate whose estimated cost is higher is out. A candidate with *no* price is
   out too (``"cannot check the cost cap"``): a cap that cannot be checked is not silently waived.
3. The remaining *primary* candidates are ordered by ``strategy`` (``priority`` keeps the declared order;
   ``cost`` puts the cheapest estimate first, unpriced models last). The first is the model tried first.
4. Everything else still usable (the other primaries and the fallback-only models) follows, ordered by
   ``fallback_order``: ``priority`` (declared order), ``cost`` (cheapest first, unpriced last) or an
   explicit list of ids (only those, in that order).
5. ``max_models`` cuts the chain to that many models; ``fallback_enabled=False`` leaves only the first.

Ties in cost keep the declared order, so a result never depends on hash order.
"""

from __future__ import annotations

from collections.abc import Sequence

from orqestra.core.models import OrqestraModel
from orqestra.llm.routing.estimate import Estimate

__all__ = ["Candidate", "Plan", "order_candidates", "plan_chain"]

CAP_UNCHECKABLE = "cannot check the cost cap: no price for this model (give its Model input_cost_per_mtok and output_cost_per_mtok, or drop max_cost_per_request)"


class Candidate(OrqestraModel):
    """One configured model considered for a request.

    Attributes:
        id: The model id used in settings.
        estimate: Pre-call estimate on this model, if one could be made.
        skip: Why this model cannot be used, or ``None`` if it can.
    """

    id: str
    estimate: Estimate | None = None
    skip: str | None = None

    @property
    def cost(self) -> float | None:
        """Estimated cost in USD, or ``None`` when unknown."""
        return None if self.estimate is None else self.estimate.cost_usd


class Plan(OrqestraModel):
    """The outcome of planning one request.

    Attributes:
        chain: Models to try, in order. May be empty.
        skipped: Every candidate left out, each with its ``skip`` reason.
    """

    chain: tuple[Candidate, ...] = ()
    skipped: tuple[Candidate, ...] = ()


def order_candidates(candidates: Sequence[Candidate], strategy: str) -> list[Candidate]:
    """Order ``candidates`` by ``strategy`` (``priority`` / ``listed`` or ``cost``).

    The sort is stable: equal costs keep their declared order, and unpriced candidates go last.
    """
    if strategy in ("priority", "listed"):
        return list(candidates)

    if strategy == "cost":
        priced = [c for c in candidates if c.cost is not None]
        unpriced = [c for c in candidates if c.cost is None]

        return (
            sorted(priced, key=lambda c: c.cost if c.cost is not None else 0.0)
            + unpriced
        )

    raise ValueError(f"Unknown strategy {strategy!r}: use 'priority' or 'cost'.")


def _skipped(candidate: Candidate, reason: str) -> Candidate:
    return candidate.evolve(skip=reason)


def _apply_cap(
    candidates: Sequence[Candidate], max_cost: float | None
) -> tuple[list[Candidate], list[Candidate]]:
    """Split into (usable, skipped), recording why each skipped one was dropped."""
    usable: list[Candidate] = []
    skipped: list[Candidate] = []

    for candidate in candidates:
        if candidate.skip is not None:
            skipped.append(candidate)
        elif max_cost is not None and candidate.cost is None:
            skipped.append(_skipped(candidate, CAP_UNCHECKABLE))
        elif (
            max_cost is not None
            and candidate.cost is not None
            and candidate.cost > max_cost
        ):
            skipped.append(
                _skipped(
                    candidate,
                    f"estimated cost ${candidate.cost:.6f} is over the cap ${max_cost:.6f}",
                )
            )
        else:
            usable.append(candidate)

    return usable, skipped


def plan_chain(
    primary: Sequence[Candidate],
    others: Sequence[Candidate] = (),
    *,
    strategy: str = "priority",
    fallback_order: str | Sequence[str] = "priority",
    max_cost: float | None = None,
    max_models: int | None = None,
    fallback_enabled: bool = True,
) -> Plan:
    """Build the ordered chain of models for one request (rules in the module notes).

    Args:
        primary: Candidates for the first attempt, in declared order.
        others: Fallback-only candidates, in declared order.
        strategy: How ``primary`` is ordered.
        fallback_order: ``priority``, ``cost`` or an explicit list of ids for everything after the first.
        max_cost: Per-request cost cap in USD.
        max_models: Longest chain allowed.
        fallback_enabled: When false only the first model is kept.
    """
    if max_models is not None and max_models < 1:
        raise ValueError("max_models must be at least 1.")

    usable_primary, skipped = _apply_cap(primary, max_cost)
    usable_others, skipped_others = _apply_cap(others, max_cost)
    skipped += skipped_others

    ordered = order_candidates(usable_primary, strategy)
    first, rest_primary = ordered[:1], ordered[1:]
    pool = rest_primary + usable_others

    if isinstance(fallback_order, str):
        tail = order_candidates(pool, fallback_order)
    else:
        by_id = {c.id: c for c in pool}
        tail = [by_id[i] for i in dict.fromkeys(fallback_order) if i in by_id]

        for candidate in pool:
            if candidate not in tail:
                skipped.append(
                    _skipped(candidate, "not in the explicit fallback order")
                )

    chain = first + tail

    if not fallback_enabled:
        for candidate in chain[1:]:
            skipped.append(_skipped(candidate, "fallback is disabled"))

        chain = chain[:1]

    if max_models is not None:
        for candidate in chain[max_models:]:
            skipped.append(_skipped(candidate, f"beyond max_models={max_models}"))

        chain = chain[:max_models]

    return Plan(chain=tuple(chain), skipped=tuple(skipped))
