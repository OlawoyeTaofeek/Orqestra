"""Reserving a model call's worst case on the run's budget before it is sent.

``LLM`` calls ``reserve_call`` once per model it tries. The reservation is the
prompt's estimated size plus the most output the call may produce (``max_tokens``,
or the model's own limit), priced with the model's rates. Calls running at the
same time therefore cannot all spend the same remaining money.

A call that sets no ``max_tokens`` is not refused just because the model *could*
write more than the budget can pay for: it is given the largest ``max_tokens``
the budget still covers (at least ``MIN_OUTPUT_TOKENS``), so the limit holds and
the call still runs.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

from orqestra.core.context import BudgetHold, RunContext
from orqestra.core.stores import InMemoryBudgetStore
from orqestra.core.types import ChatRequest
from orqestra.llm.pricing import Price
from orqestra.llm.routing.estimate import estimate_request
from orqestra.llm.routing.target import Target

__all__ = ["MIN_OUTPUT_TOKENS", "affordable_output", "areserve_call", "reserve_call"]

MIN_OUTPUT_TOKENS = 16
"""The smallest ``max_tokens`` a budget may cap a call to; below it the call is refused (some providers reject less)."""


def affordable_output(remaining: dict[str, float], input_tokens: int, price: Price | None, wanted: int) -> int | None:
    """The most output tokens (up to ``wanted``) the remaining budget covers, or ``None`` when nothing limits it."""
    caps: list[int] = []

    if "output_tokens" in remaining:
        caps.append(int(remaining["output_tokens"]))

    if "total_tokens" in remaining:
        caps.append(int(remaining["total_tokens"]) - input_tokens)

    if "cost_usd" in remaining and price is not None:
        money = remaining["cost_usd"]
        low, high = -1, wanted  # largest n with cost(n) <= money; -1 when even the prompt does not fit

        while low < high:
            middle = (low + high + 1) // 2
            cost = price.estimate(input_tokens, max(middle, 0))

            if cost is not None and cost <= money:
                low = middle
            else:
                high = middle - 1

        caps.append(low)

    return min(caps) if caps else None


def requested_service_tier(request: ChatRequest) -> object:
    """A ``service_tier`` asked for in ``provider_options`` (any provider's section), or ``None``."""
    for options in request.provider_options.values():
        if isinstance(options, Mapping) and options.get("service_tier") is not None:
            return options["service_tier"]

    return None


def reserve_call(ctx: RunContext, target: Target, request: ChatRequest) -> tuple[ChatRequest, BudgetHold | None]:
    """Reserve ``request`` on ``target`` against the run's budget.

    Returns:
        The request to send (with a ``max_tokens`` the budget covers, when it set none) and the hold to settle
        with the real usage, or ``None`` when the run has no budget.

    Raises:
        BudgetExceededError: Even the smallest useful call does not fit in what is left.
        PricingUnavailableError: The price is unknown and a budget with a cost limit blocks unpriced calls.
    """
    budget = ctx.budget

    if budget is None:
        return request, None

    # a call asking for another service tier is reserved at that tier's price, or as unpriced when it is unknown
    price = target.price.for_service_tier(requested_service_tier(request)) if target.price is not None else None
    estimate = estimate_request(request, price, target.capabilities)
    output_tokens = estimate.output_tokens

    if request.max_tokens is None:
        affordable = affordable_output(budget.remaining(), estimate.input_tokens, price, output_tokens)

        if affordable is not None and MIN_OUTPUT_TOKENS <= affordable < output_tokens:
            output_tokens = affordable
            request = request.evolve(max_tokens=affordable)

    cost = None if price is None else price.estimate(estimate.input_tokens, output_tokens)
    hold = ctx.reserve(cost_usd=cost, input_tokens=estimate.input_tokens, output_tokens=output_tokens, label=target.label)

    return request, hold


async def areserve_call(ctx: RunContext, target: Target, request: ChatRequest) -> tuple[ChatRequest, BudgetHold | None]:
    """``reserve_call`` from async code: a budget store that does I/O (SQLite) is read and written off the event loop."""
    budget = ctx.budget

    if budget is None or all(isinstance(b.store, InMemoryBudgetStore) for b in budget.chain()):
        return reserve_call(ctx, target, request)

    return await asyncio.to_thread(reserve_call, ctx, target, request)
