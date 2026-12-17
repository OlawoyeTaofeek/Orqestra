"""Turn a customer's message into checked Python data.

    python examples/03_typed_output.py
"""

import sys
from typing import Literal

from pydantic import BaseModel, Field

import orqestra as oq

MESSAGE = (
    "Good morning! Na Chidi be this. Abeg send me 2 bags of rice at 85,000 each "
    "and 3 cartons of indomie, 12,500 per one. Bring am come Yaba."
)


class Item(BaseModel):
    name: str
    quantity: int
    unit_price_ngn: int


class Order(BaseModel):
    customer: str
    items: list[Item]
    delivery_area: str | None = Field(description="Where to deliver, or null if it is not said")
    mood: Literal["happy", "neutral", "angry"]


def main(llm: oq.LLM) -> None:
    try:
        order = llm.chat(f"Extract the order:\n{MESSAGE}", response_format=Order, max_tokens=1500).parsed
    except oq.StructuredOutputError as error:  # the answer did not fit: never use half-right data
        print("Could not read the order:", error)
        return

    for item in order.items:
        print(f"{item.quantity} x {item.name} at NGN {item.unit_price_ngn:,}")

    total = sum(item.quantity * item.unit_price_ngn for item in order.items)  # let Python do the arithmetic
    print(f"{order.customer}, {order.delivery_area}: NGN {total:,}")


if __name__ == "__main__":
    main(oq.LLM(sys.argv[1] if len(sys.argv) > 1 else "openai:gpt-4o-mini"))
