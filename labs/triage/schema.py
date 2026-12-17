from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal[
    "order_status",
    "delivery",
    "refund",
    "product_question",
    "complaint",
    "payment_issue",
    "other",
]


class Classification(BaseModel):
    """What the customer wants. This is the model's structured output."""

    intent: Intent = Field(
        description=(
            "Main reason for the message. order_status = where is my order; "
            "delivery = address, rider or delay problems; refund = wants money back "
            "or a return; payment_issue = charged but no order, double charge, "
            "failed payment; complaint = anger about service with no concrete ask."
        )
    )
    sentiment: Literal["positive", "neutral", "negative"] = Field(
        description="Customer's tone. Anger or threats to leave are negative."
    )
    urgency: Literal["low", "medium", "high"] = Field(
        description=(
            "high = money already taken, a time-critical delivery, or a threat "
            "(chargeback, police, going public). medium = a problem with a clear "
            "deadline. low = a plain question."
        )
    )
    language: str = Field(
        description="Language of the message: English, Pidgin, Yoruba, French, etc."
    )
    order_id: str | None = Field(
        default=None,
        description="Order id exactly as written, like ORD-1001. null if not stated.",
    )


class TriageResult(BaseModel):
    """What your code returns at the end of a run."""

    classification: Classification
    reply: str = Field(description="Message to send, in the customer's language.")
    handoff: bool
    handoff_reason: str | None = None
    ticket_id: str | None = None