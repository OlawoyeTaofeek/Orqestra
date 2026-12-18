"""A team of agents: a front desk that hands money questions to billing, and remembers the customer.

    python examples/07_agent_team.py

Needs OPENAI_API_KEY (or change the model). The same agents work with any provider.
"""

import orqestra as oq

ORDERS = {
    "ORD-1001": {"item": "blender", "paid_ngn": 25_000, "status": "delivered"},
    "ORD-1002": {"item": "kettle", "paid_ngn": 8_000, "status": "in transit"},
}


@oq.tool
def find_order(order_id: str) -> dict[str, object]:
    """Look up an order: the item, what the customer paid in naira, and where it is."""
    return ORDERS.get(order_id, {"error": "no such order"})


def main(llm: oq.LLM) -> None:
    billing = oq.Agent(
        name="billing",
        description="Questions about money: what a customer paid, totals, refunds.",
        instructions="You are the billing assistant of a Lagos shop. Look orders up; never guess an amount. One sentence.",
        tools=[find_order],
    )
    desk = oq.Agent(
        llm,
        name="front_desk",
        instructions="You are the front desk of a Lagos shop. Hand every question about money to billing. Be brief.",
        handoffs=[billing],  # billing uses the front desk's model, since it has none of its own
        max_cost_usd=0.05,  # for the whole conversation turn, billing included
        model_settings={"max_tokens": 1500},
    )

    first = desk.run("Hi, I'm Amaka. How much did I pay for ORD-1001?", session="amaka")
    print("Path:", " -> ".join(first.path))
    print("Answer:", first.text.strip())

    second = desk.run("What is my name?", session="amaka")  # the session remembers the first turn
    print("Answer:", second.text.strip())

    spent = [r.cost_usd for r in (first, second)]
    print("Cost:", "unknown" if None in spent else f"${sum(c for c in spent if c is not None):.6f}")


if __name__ == "__main__":
    main(oq.LLM("openai:gpt-4o-mini"))
