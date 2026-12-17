"""Let a model look things up by itself, but ask a person before money moves.

    python examples/04_tools_with_approval.py

The refund is pretend: it only prints. Answer y or n when you are asked.
"""

import asyncio
import sys

import orqestra as oq

ORDERS = {
    "ORD-1001": {"item": "blender", "status": "delivered", "amount_ngn": 25_000},
    "ORD-1002": {"item": "kettle", "status": "in transit", "amount_ngn": 8_000},
}


@oq.tool
def lookup_order(order_id: str) -> dict[str, object]:
    """Look up an order: item, status and amount.

    Args:
        order_id: The order id, like ORD-1001.
    """
    if order_id not in ORDERS:
        raise ValueError(f"There is no order {order_id}")  # the model reads this and can tell the customer

    return ORDERS[order_id]


@oq.tool(side_effects=True, needs_approval=lambda arguments: arguments["amount_ngn"] > 5_000)
def refund(order_id: str, amount_ngn: int) -> str:
    """Refund money to the customer."""
    print(f"   >>> NGN {amount_ngn:,} refunded for {order_id}")

    return "refund sent"


class AskOnScreen:
    """Asks the person at the keyboard. A real app would send a message and wait."""

    async def request(self, approval: oq.events.ApprovalRequested) -> oq.ApprovalDecision:
        question = f"   Approve {approval.tool_name} {dict(approval.arguments)}? (y/n) "
        answer = await asyncio.to_thread(input, question)

        if answer.strip().lower().startswith("y"):
            return oq.ApprovalDecision(decision="approved", decided_by="you")

        return oq.ApprovalDecision(decision="rejected", decided_by="you", reason="The manager said no.")


def main(llm: oq.LLM) -> None:
    assistant = oq.ToolLoop(
        llm,
        [lookup_order, refund],
        system="You help customers of a Lagos shop. Use the tools for facts. Be brief.",
        approvals=AskOnScreen(),
        guards=[oq.CallLimit(1, tool="refund")],  # never two refunds in one run
        max_steps=6,
    )
    result = assistant.run("My blender, ORD-1001, came broken. Please refund it in full.", max_tokens=1500)

    print("\n" + result.text)
    cost = "unknown" if result.cost_usd is None else f"${result.cost_usd:.6f}"
    print(f"({len(result.executions)} tool calls, {cost})")


if __name__ == "__main__":
    main(oq.LLM(sys.argv[1] if len(sys.argv) > 1 else "openai:gpt-4o-mini"))
