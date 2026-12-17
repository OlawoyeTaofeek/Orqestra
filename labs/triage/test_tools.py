import asyncio
import sys

import orqestra as oq
from tools import TICKETS, check_refund_policy, create_ticket, lookup_order

# (order_id, reason, eligible, reason_code, requires_human)
REFUND_CASES = [
    ("ORD-1002", "changed_mind", True, "within_window", False),
    ("ORD-1004", "changed_mind", False, "outside_return_window", False),
    ("ORD-1009", "damaged", True, "within_window", True),
    ("ORD-1009", "changed_mind", True, "within_window", False),
    ("ORD-1005", "damaged", False, "payment_not_confirmed", True),
    ("ORD-1008", "changed_mind", True, "not_shipped_yet", False),
    ("ORD-1007", "changed_mind", True, "order_cancelled", False),
    ("ORD-1003", "damaged", False, "not_delivered_yet", False),
    ("ORD-1002", "other", False, "reason_not_covered", True),
]


async def main() -> int:
    results: list[bool] = []

    def check(name: str, ok: bool, got: object = None) -> None:
        results.append(ok)
        print("PASS" if ok else "FAIL", name)
        if not ok:
            print("     got:", got)

    # lookup_order
    r = await lookup_order.invoke({"order_id": "ORD-1001"})
    check("lookup ORD-1001", r.get("status") == "shipped" and "customer" not in r, r)
    r = await lookup_order.invoke({"order_id": " ord-1003 "})
    check("lookup normalises id and keeps note", r.get("order_id") == "ORD-1003" and "note" in r, r)
    r = await lookup_order.invoke({"order_id": "ORD-9999"})
    check("lookup unknown order", r == {"error": "order_not_found"}, r)

    # check_refund_policy
    for order_id, reason, eligible, why, human in REFUND_CASES:
        r = await check_refund_policy.invoke({"order_id": order_id, "reason": reason})
        got = (r.get("eligible"), r.get("reason"), r.get("requires_human"))
        check(f"refund {order_id} {reason}", got == (eligible, why, human), r)

    r = await check_refund_policy.invoke({"order_id": "ORD-9999", "reason": "damaged"})
    check("refund unknown order", r == {"error": "order_not_found"}, r)

    # create_ticket (starts from a clean file so ids are predictable)
    TICKETS.unlink(missing_ok=True)
    t1 = await create_ticket.invoke({"summary": "Cracked TV", "priority": "high", "order_id": "ord-1009"})
    t2 = await create_ticket.invoke({"summary": "General complaint", "priority": "low"})
    lines = TICKETS.read_text(encoding="utf-8").splitlines()
    check("ticket ids", (t1["ticket_id"], t2["ticket_id"]) == ("TKT-0001", "TKT-0002"), (t1, t2))
    check("ticket file has 2 lines", len(lines) == 2, lines)
    check("ticket order id normalised", t1["order_id"] == "ORD-1009" and t2["order_id"] is None, (t1, t2))

    # bad arguments must be rejected before the function runs
    for name, tool, args in [
        ("bad reason", check_refund_policy, {"order_id": "ORD-1002", "reason": "banana"}),
        ("missing argument", lookup_order, {}),
        ("bad priority", create_ticket, {"summary": "x", "priority": "urgent"}),
    ]:
        try:
            await tool.invoke(args)
            check(f"{name} rejected", False, "no error raised")
        except oq.errors.ToolArgumentsError:
            check(f"{name} rejected", True)

    print(f"\n{sum(results)}/{len(results)} passed")
    print("tool names:", lookup_order.name, check_refund_policy.name, create_ticket.name)
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))