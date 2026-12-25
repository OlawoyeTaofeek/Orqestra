"""Pay a supplier safely: a payment whose reply is lost is looked up, never sent twice.

    python examples/06_payments_never_twice.py

The bank is pretend, and it loses its first reply on purpose: the transfer goes through, but the
network drops before the answer comes back. A naive agent would be told "failed" and pay again.
"""

import sys

import httpx2

import orqestra as oq
from orqestra.tools import Outcome, SideEffect


class Bank:
    """Stands in for a payments API (Paystack, Flutterwave, M-Pesa ...). It remembers transfers by idempotency key."""

    def __init__(self) -> None:
        self.transfers: dict[str, tuple[str, int]] = {}
        self.lose_next_reply = True

    def transfer(self, key: str, account: str, amount_ngn: int) -> str:
        self.transfers.setdefault(key, (account, amount_ngn))

        if self.lose_next_reply:
            self.lose_next_reply = False
            raise httpx2.ReadTimeout("the network dropped after the bank received the transfer")

        return f"NGN {amount_ngn:,} sent to {account}"


bank = Bank()


def find_transfer(effect: SideEffect) -> Outcome:
    """Did the transfer happen? Ask the bank by the key it was sent with."""
    found = bank.transfers.get(effect.idempotency_key)

    if found is None:
        return Outcome.not_done("the bank has no such transfer")

    account, amount = found
    return Outcome.done(f"NGN {amount:,} sent to {account}", reason="found at the bank")


def reverse_transfer(effect: SideEffect) -> None:
    """Undo one transfer if a later step of the run fails."""
    print(f"   >>> reversing {effect.result} (key {effect.undo_key})")


@oq.tool(
    side_effects=True,
    check=find_transfer,
    undo=reverse_transfer,
    idempotency_key=lambda arguments: f"invoice:{arguments['invoice']}",  # one payment per invoice, ever
)
def pay_supplier(invoice: str, account: str, amount_ngn: int, ctx: oq.ToolContext) -> str:
    """Pay a supplier's invoice by bank transfer.

    Args:
        invoice: The invoice number, like INV-77.
        account: The supplier's 10-digit account number.
        amount_ngn: The amount in naira.
    """
    return bank.transfer(ctx.idempotency_key, account, amount_ngn)


def main(llm: oq.LLM) -> None:
    accounts = oq.ToolLoop(llm, [pay_supplier], system="You pay supplier invoices. Be brief.", max_steps=4, undo_on_failure=True)
    run = oq.RunContext(budget=oq.Budget(max_cost_usd=0.05))

    first = accounts.run("Pay invoice INV-77: NGN 150,000 to account 0123456789.", context=run, max_tokens=1500)
    print(first.text)

    # Someone asks again. The invoice is the key, so it is the same payment: the first result comes back, no new transfer.
    again = accounts.run("Pay invoice INV-77 again: NGN 150,000 to account 0123456789.", max_tokens=1500)
    print(again.text)

    print(f"\nTransfers at the bank: {len(bank.transfers)}")
    replayed = sum(e.cached for e in again.executions)
    print(f"Payments given back instead of sent again: {replayed}")


if __name__ == "__main__":
    main(oq.LLM(sys.argv[1] if len(sys.argv) > 1 else "openai:gpt-4o-mini"))
