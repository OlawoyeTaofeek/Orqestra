# lab/triage/agent.py
from __future__ import annotations

import asyncio
import json
from typing import Any

import orqestra as oq
from data import MESSAGES
from dotenv import load_dotenv
from tools import CLASSIFY_SYSTEM, REPLY_SYSTEM
from schema import Classification, TriageResult
from tools import TOOLS, create_ticket

load_dotenv(r"C:\Users\user\Desktop\Orqestra-sdk\src\.env")

MAX_ROUNDS = 5
FALLBACK_REPLY = "Thanks for your message. A member of our team will look into this and contact you."

# 1. MODELS ---------------------------------------------------------------
llm = oq.LLM(
    models=[
        oq.Model("gemini:gemini-3.1-flash-lite", id="gemini", max_tokens=600, reasoning="off"),
        oq.Model("openai:gpt-4o-mini", id="openai", max_tokens=600),
        oq.Model("together:meta-llama/Llama-3.3-70B-Instruct-Turbo", id="together", max_tokens=600),
    ],
    routing=oq.Routing(strategy="cost"),
    retry=oq.Retry(max_attempts=2),
    fallback=oq.Fallback(order="priority", cooldown=60),
)
executor = oq.tools.ToolExecutor(TOOLS)


# 2. CLASSIFY: one call, structured output ---------------------------------
async def classify(text: str, ctx: oq.RunContext) -> Classification:
    r = await llm.achat(text, system=CLASSIFY_SYSTEM, response_format=Classification, context=ctx)

    if not isinstance(r.parsed, Classification):
        raise TypeError(f"Expected a Classification, got {type(r.parsed).__name__}")

    return r.parsed


# 3. TOOL LOOP: the model asks, you execute, repeat ------------------------
def _result_data(e: oq.ToolExecution) -> Any:
    """A tool result as Python data (the executor sends results to the model as JSON text)."""
    content = e.result.content

    if isinstance(content, list):
        content = "".join(getattr(part, "text", "") for part in content)

    try:
        return json.loads(content)
    except (TypeError, ValueError):
        return content


async def answer(text: str, c: Classification, ctx: oq.RunContext) -> tuple[str, list[dict[str, Any]]]:
    """Returns the reply text ("" if the model never finished) and what each tool returned."""
    messages = [oq.user(f"{text}\n\n[classification: {c.model_dump_json()}]")]
    outcomes: list[dict[str, Any]] = []

    for _ in range(MAX_ROUNDS):
        ctx.begin_step()
        r = await llm.achat(messages, system=REPLY_SYSTEM, tools=executor.specs(), context=ctx)
        messages.append(r.message)

        if not r.has_tool_calls:
            return r.text.strip(), outcomes

        for e in await executor.execute_many(r.tool_calls, ctx):
            messages.append(e.message)
            outcomes.append(
                {
                    "tool": e.call.name,
                    "arguments": e.call.arguments,
                    "is_error": e.is_error,
                    "duration_ms": e.duration_ms,
                    "result": _result_data(e),
                }
            )

    return "", outcomes


# 4. HANDOFF: plain Python rules, no model --------------------------------
def decide_handoff(c: Classification, outcomes: list[dict[str, Any]]) -> tuple[bool, str | None]:
    reasons: list[str] = []

    for o in outcomes:
        result = o["result"]

        if o["is_error"]:
            reasons.append("tool_error")
        elif o["tool"] == "check_refund_policy" and isinstance(result, dict) and result.get("requires_human"):
            reasons.append("policy_requires_human")

    if c.intent == "payment_issue":
        reasons.append("payment_issue")

    if c.urgency == "high" and c.sentiment == "negative":
        reasons.append("high_urgency_negative")

    if c.intent == "complaint" and c.order_id is None:
        reasons.append("complaint_without_order")

    unique = list(dict.fromkeys(reasons))  # remove duplicates, keep order

    return bool(unique), ", ".join(unique) or None


def ticket_id_from(outcomes: list[dict[str, Any]]) -> str | None:
    """The id of a ticket the model already created, if any."""
    for o in outcomes:
        result = o["result"]

        if o["tool"] == "create_ticket" and isinstance(result, dict) and "ticket_id" in result:
            return str(result["ticket_id"])

    return None


# 5. THE RUN ---------------------------------------------------------------
async def triage(text: str) -> tuple[TriageResult, float | None]:
    """Triage one message. Returns the result and what the run cost in USD."""
    ctx = oq.RunContext(agent="triage", bus=llm.bus, budget=oq.Budget(max_cost_usd=0.02))
    ctx.emit(oq.events.RunStarted(name="triage", input_preview=text[:200]))

    c = await classify(text, ctx)
    reply, outcomes = await answer(text, c, ctx)
    handoff, why = decide_handoff(c, outcomes)

    if not reply:  # the loop ran out of rounds
        reply = FALLBACK_REPLY
        handoff = True
        why = ", ".join(filter(None, [why, "agent_did_not_finish"]))

    ticket_id = ticket_id_from(outcomes)

    if handoff and ticket_id is None:  # the model forgot: the code makes sure a person is told
        ticket = await create_ticket.invoke(
            {
                "summary": f"[{c.intent}] {text[:300]} (handoff: {why})",
                "priority": "high" if c.urgency == "high" else "medium",
                "order_id": c.order_id,
            }
        )
        ticket_id = ticket["ticket_id"]
        reply = f"{reply} A team member will contact you shortly. Ticket: {ticket_id}."

    result = TriageResult(
        classification=c,
        reply=reply,
        handoff=handoff,
        handoff_reason=why,
        ticket_id=ticket_id,
    )
    ctx.emit(oq.events.RunCompleted(output_preview=reply[:200], usage=ctx.usage, iterations=ctx.step))

    return result, ctx.usage.cost_usd


# 6. RUN ALL MESSAGES AND COMPARE WITH WHAT YOU EXPECTED -------------------
def mark(ok: bool) -> str:
    return "OK " if ok else "BAD"


async def main() -> None:
    total = 0.0

    try:
        for m in MESSAGES:
            expect = m["expect"]

            try:
                result, cost = await triage(m["text"])
            except Exception as exc:  # one failing message must not stop the batch
                print(f"[{m['id']}] FAILED: {type(exc).__name__}: {exc}\n")
                continue

            c = result.classification
            total += cost or 0.0

            print(f"[{m['id']}] {m['text'][:70]}")
            print(f"    intent   {mark(c.intent == expect.get('intent', c.intent))} {c.intent}"
                  f"  (expected {expect.get('intent', '-')})")
            print(f"    handoff  {mark(result.handoff == expect.get('handoff', result.handoff))} {result.handoff}"
                  f"  (expected {expect.get('handoff', '-')})  why: {result.handoff_reason}")
            print(f"    other    sentiment={c.sentiment} urgency={c.urgency} language={c.language} "
                  f"order_id={c.order_id} ticket={result.ticket_id} cost=${cost}")
            print(f"    reply    {result.reply}")
            if "note" in expect:
                print(f"    note     {expect['note']}")
            print()
    finally:
        await llm.aclose()

    print(f"Total cost: ${total:.5f}")


if __name__ == "__main__":
    asyncio.run(main())