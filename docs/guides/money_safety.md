# Money safety: never twice, and limits that hold

An AI that moves money must not pay twice, and must not spend more than it is allowed. Networks drop, processes
crash and models repeat themselves, so neither happens by luck. This guide shows what Orqestra guarantees, how,
and what you still decide.

## Actions that must happen once

Mark any tool that changes something outside your program (a payment, a refund, an SMS, a database write) with
`side_effects=True`. From then on:

| What happens | What Orqestra does |
|---|---|
| The tool succeeds | records the result under the call's idempotency key |
| The same call comes again (a resumed run, a model that repeats itself) | gives back the first result; the tool does not run |
| The tool fails and it is **certain** nothing happened: no connection was made, the server refused with 4xx, the arguments were invalid, or your tool raised a `ToolError` itself | tells the model it failed, and the model may try again |
| Anything else: a timeout, a connection dropped after sending, a 5xx, a crash in your tool's code | asks your `check` function; without one, stops the run with `ToolOutcomeUnknownError` |

The middle rows are the dangerous ones. A payment API that times out may have taken the money. If the model is
told "failed", it pays again. Orqestra never tells it that unless it is sure.

### Send the key to the other side

Every call gets `ctx.idempotency_key`: the same on every retry, on a resumed run and after a crash. Pass it to the
payment API (most accept an idempotency header), so the provider also refuses a repeat.

```python
import orqestra as oq


@oq.tool(side_effects=True)
def charge(order_id: str, amount_ngn: int, ctx: oq.ToolContext) -> str:
    """Charge the customer for an order."""
    return payments.charge(amount_ngn, idempotency_key=ctx.idempotency_key)
```

### One action per invoice, across every run

The default key comes from the run, the step, the tool and the arguments. When the action has a natural identity,
say so, and it happens once however many runs ask for it:

```python
@oq.tool(side_effects=True, idempotency_key=lambda args: f"refund:{args['order_id']}")
def refund(order_id: str, amount_ngn: int, ctx: oq.ToolContext) -> str:
    """Refund an order."""
    ...
```

### Let Orqestra find out instead of stopping

A `check` function looks the action up and answers with an `Outcome`:

```python
from orqestra.tools import Outcome, SideEffect


def find_charge(effect: SideEffect) -> Outcome:
    payment = payments.find(idempotency_key=effect.idempotency_key)

    if payment is None:
        return Outcome.not_done()                    # safe to run again, once, with the same key
    if payment.status == "pending":
        return Outcome.unknown("still pending")      # stop; a person decides
    return Outcome.done(f"charged {payment.amount}") # the model is given this as the result


@oq.tool(side_effects=True, check=find_charge)
def charge(order_id: str, amount_ngn: int, ctx: oq.ToolContext) -> str:
    ...
```

A check that raises, times out or returns something else counts as `unknown`, never as "not done".

### Resolve an unknown outcome

`ToolOutcomeUnknownError` carries the `idempotency_key`. Look the action up, then record the answer in the
executor's store, and the next run continues correctly:

```python
store.complete(key, {"tool_call_id": "manual", "content": "charged 25000 (confirmed with the bank)"})  # it happened
store.release(key)                                                                                    # it did not
store.unresolved()  # every action still waiting for an answer
```

### Survive a restart

By default the record of actions lives in memory, so it protects one process. To protect across restarts and
between workers on one machine, keep it in SQLite:

```python
from orqestra.stores import SQLiteIdempotencyStore

shop = oq.ToolLoop(llm, [charge, refund], idempotency=SQLiteIdempotencyStore("state.db"))
```

An action claimed by a process that then died stays "started" in the file. When it comes up again, it is checked,
never repeated. A claim younger than `claim_lease` (5 minutes by default) counts as still in progress elsewhere and
is refused.

### Undo

Give a tool an `undo` function and `ToolLoop(undo_on_failure=True)` reverses the run's completed actions, newest
first, when the run fails. Send `effect.undo_key` with the reverse action, so the undo also happens once. If an
undo fails, `CompensationError` names what still needs a person.

```python
def refund_charge(effect: SideEffect) -> None:
    payments.refund(effect.result, idempotency_key=effect.undo_key)


@oq.tool(side_effects=True, check=find_charge, undo=refund_charge)
def charge(order_id: str, amount_ngn: int, ctx: oq.ToolContext) -> str:
    ...
```

### What is proven

The test suite interrupts payments at every point: before and after the claim, before and after the charge, a reply
lost on the wire, and before and after the result is saved. It does this 4,000 times in memory and 200 times on
SQLite, and kills real processes with `os._exit`. Every payment is charged once, or reported unknown. Never twice.
With a `check`, every one ends charged exactly once.

## Spending limits that hold

```python
run = oq.RunContext(budget=oq.Budget(max_cost_usd=0.50, max_llm_calls=20))
answer = llm.chat("...", context=run)
```

Before each model call, Orqestra **reserves** the call's worst case: the prompt's estimated size, plus `max_tokens`
(or the model's own output limit), at the model's price. The call is sent only if that fits in what is left, after
what was spent and what calls still running have reserved. Afterwards the reservation is replaced by the real cost.
So 50 calls running at once cannot each spend "the last $1".

- **A call without `max_tokens`** is not refused because the model could write more than the budget can pay for: it
  is given the largest `max_tokens` the budget still covers (at least 16).
- **A call with `max_tokens`** that the budget cannot cover is refused before it is sent.
- **An unknown price** cannot be checked against a cost limit, so it is refused. Give the model a price
  (`oq.Model(..., input_cost_per_mtok=..., output_cost_per_mtok=...)`) or allow it with `Budget(unpriced="allow")`,
  which counts its tokens only.
- **Tool calls** are counted atomically before they run, so parallel calls cannot pass `max_tool_calls`.
- **Over the limit:** a call is refused, not cut off. The only way to spend past a limit is a prompt that
  turns out bigger than its estimate.

The test suite sends 500 calls at once against a $5 budget, with answers of random length, and checks the total
never passes $5.

### One budget for many workers

```python
from orqestra.stores import SQLiteBudgetStore

tenant = oq.Budget(max_cost_usd=100, name="tenant:acme", store=SQLiteBudgetStore("state.db"))
run = oq.RunContext(budget=oq.Budget(max_cost_usd=0.50, parent=tenant))
```

Every process that opens the same file shares the counters of a budget with the same name. A reservation left by a
crashed worker expires after `hold_ttl` seconds (10 minutes by default). Workers on several machines will need a
networked store with the same interface (Redis or Postgres, planned).

### Limits from the settings file

A `budget:` section in `llm.yml` applies to every run a client starts by itself (`llm.chat(...)` without a
`context`, and `ToolLoop` runs). A `RunContext` you pass keeps its own budget. See the
[settings guide](yaml_config.md).

## What is not covered yet

- A budget refusal does not move on to a cheaper model in the fallback list; it stops the call.
- The stores are for one machine. Several machines need Redis or Postgres versions (planned).
- Tool costs (a paid search API, an SMS fee) do not count toward `max_cost_usd` yet.
