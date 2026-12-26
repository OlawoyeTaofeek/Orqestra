"""Proof of SCOPE.md D1: interrupt a payment at every point, many times; it is charged once or reported unknown. Never twice.

Each trial pays one order. Before every attempt a crash point is drawn at random: the process dies (a
``BaseException`` that nothing in Orqestra catches, or a real ``os._exit``) before the claim, after it, before the
charge, after the charge, while the reply is on the wire, before the result is saved or after. Then a new executor
(a restarted process: nothing kept in memory, only the store) tries the same order again, until it succeeds or
Orqestra reports the outcome as unknown.
"""

from __future__ import annotations

import asyncio
import os
import random
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import httpx2
import pytest

import orqestra as oq
from orqestra.stores import InMemoryIdempotencyStore, SQLiteIdempotencyStore
from orqestra.tools import Outcome, SideEffect, ToolExecutor

ROOT = Path(__file__).resolve().parents[3]
POINTS = [
    None,
    "before_claim",
    "after_claim",
    "before_charge",
    "after_charge",  # charged, then the process dies before the tool returns
    "reply_lost",  # charged, then the connection drops (no crash)
    "before_complete",
    "after_complete",
]


class Crash(BaseException):
    """The process died here."""


class Gateway:
    """A payment provider. ``dedupe``: it honours idempotency keys (most do); without it only Orqestra protects."""

    def __init__(self, *, dedupe: bool) -> None:
        self.dedupe = dedupe
        self.charges: list[str] = []
        self.point: str | None = None

    def charge(self, key: str) -> str:
        if self.point == "before_charge":
            raise Crash

        if not (self.dedupe and key in self.charges):
            self.charges.append(key)

        if self.point == "after_charge":
            raise Crash

        if self.point == "reply_lost":
            raise httpx2.ReadError("connection reset after the request was sent")

        return "paid"

    def find(self, effect: SideEffect) -> Outcome:
        return Outcome.done("paid") if effect.idempotency_key in self.charges else Outcome.not_done()


class CrashingStore:
    """Wraps a real store and dies at the crash points that belong to it."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.gateway: Gateway | None = None

    def _point(self) -> str | None:
        return self.gateway.point if self.gateway is not None else None

    def claim(self, *args: Any, **kwargs: Any) -> Any:
        if self._point() == "before_claim":
            raise Crash

        record = self.inner.claim(*args, **kwargs)

        if self._point() == "after_claim":
            raise Crash

        return record

    def complete(self, *args: Any, **kwargs: Any) -> None:
        if self._point() == "before_complete":
            raise Crash

        self.inner.complete(*args, **kwargs)

        if self._point() == "after_complete":
            raise Crash

    def take_over(self, *args: Any, **kwargs: Any) -> Any:
        return self.inner.take_over(*args, **kwargs)

    def release(self, key: str) -> None:
        self.inner.release(key)

    def get(self, key: str) -> Any:
        return self.inner.get(key)


def pay_tool(gateway: Gateway, *, with_check: bool) -> Any:
    @oq.tool(side_effects=True, idempotency_key=lambda a: a["order_id"], **({"check": gateway.find} if with_check else {}))
    async def pay(order_id: str, ctx: oq.ToolContext) -> str:
        """Charge the customer for the order."""
        return gateway.charge(ctx.idempotency_key)

    return pay


def trial(rng: random.Random, store: Any, *, dedupe: bool, with_check: bool, order: str) -> tuple[str, int]:
    """Pay ``order`` through crashes until it succeeds or is reported unknown. Returns (how it ended, times charged)."""
    gateway = Gateway(dedupe=dedupe)
    store = CrashingStore(store)
    store.gateway = gateway

    for attempt in range(12):
        gateway.point = rng.choice(POINTS) if attempt < 10 else None  # the last attempts run undisturbed
        executor = ToolExecutor([pay_tool(gateway, with_check=with_check)], idempotency=store, claim_lease=0)

        try:
            execution = asyncio.run(executor.execute(oq.ToolCall(name="pay", arguments={"order_id": order})))
        except Crash:
            continue  # the process died; the next loop is the restart
        except oq.ToolOutcomeUnknownError:
            return "unknown", len(gateway.charges)

        if execution.is_error:
            continue  # a certain failure: the model would ask again

        return "paid", len(gateway.charges)

    return "gave up", len(gateway.charges)  # pragma: no cover - twelve attempts always end


@pytest.mark.parametrize("dedupe", [True, False], ids=["gateway-dedupes", "gateway-does-not"])
@pytest.mark.parametrize("with_check", [True, False], ids=["with-check", "no-check"])
def test_1000_interrupted_payments_are_never_charged_twice(dedupe: bool, with_check: bool) -> None:
    rng = random.Random(f"{dedupe}-{with_check}")
    store = InMemoryIdempotencyStore()  # it outlives each "process", as a database does
    endings: dict[str, int] = {}

    for number in range(1000):
        ending, charged = trial(rng, store, dedupe=dedupe, with_check=with_check, order=f"ORD-{number}")
        endings[ending] = endings.get(ending, 0) + 1

        assert charged <= 1, f"order {number} was charged {charged} times"

        if ending == "paid":
            assert charged == 1

    if with_check:
        assert endings == {"paid": 1000}  # a check that can always tell resolves every crash
    else:
        assert endings.get("unknown", 0) > 0 and endings.get("gave up", 0) == 0


def test_200_interrupted_payments_on_sqlite(tmp_path: Path) -> None:
    rng = random.Random(7)
    store = SQLiteIdempotencyStore(tmp_path / "state.db")

    for number in range(200):
        ending, charged = trial(rng, store, dedupe=False, with_check=True, order=f"ORD-{number}")

        assert (ending, charged) == ("paid", 1)


# ============================================================================
# A REAL PROCESS KILL
# ============================================================================

WORKER = textwrap.dedent(
    """
    import asyncio, os, sqlite3, sys
    import orqestra as oq
    from orqestra.stores import SQLiteIdempotencyStore
    from orqestra.tools import Outcome, ToolExecutor

    state, bank, point = sys.argv[1], sys.argv[2], sys.argv[3]
    db = sqlite3.connect(bank, isolation_level=None, check_same_thread=False)
    db.execute("CREATE TABLE IF NOT EXISTS charges (key TEXT)")

    def find(effect):
        found = db.execute("SELECT 1 FROM charges WHERE key = ?", (effect.idempotency_key,)).fetchone()
        return Outcome.done("paid") if found else Outcome.not_done()

    @oq.tool(side_effects=True, idempotency_key=lambda a: a["order_id"], check=find)
    async def pay(order_id: str, ctx: oq.ToolContext) -> str:
        "Charge the customer."
        if point == "before_charge":
            os._exit(9)
        db.execute("INSERT INTO charges VALUES (?)", (ctx.idempotency_key,))  # this bank does not dedupe
        if point == "after_charge":
            os._exit(9)
        return "paid"

    store = SQLiteIdempotencyStore(state)
    if point == "before_complete":
        original = store.complete
        store.complete = lambda *a, **k: os._exit(9)

    executor = ToolExecutor([pay], idempotency=store, claim_lease=0)
    execution = asyncio.run(executor.execute(oq.ToolCall(name="pay", arguments={"order_id": "ORD-1"})))
    print(execution.result.content)
    """
)


@pytest.mark.parametrize("point", ["before_charge", "after_charge", "before_complete"])
def test_a_process_killed_mid_payment_charges_once_after_restart(tmp_path: Path, point: str) -> None:
    script = tmp_path / "worker.py"
    script.write_text(WORKER, encoding="utf-8")
    state, bank = tmp_path / "state.db", tmp_path / "bank.db"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    killed = subprocess.run([sys.executable, str(script), str(state), str(bank), point], capture_output=True, text=True, env=env, timeout=120)
    restarted = subprocess.run([sys.executable, str(script), str(state), str(bank), "none"], capture_output=True, text=True, env=env, timeout=120)

    assert killed.returncode == 9, killed.stderr
    assert restarted.returncode == 0 and restarted.stdout.strip() == "paid", restarted.stderr

    with sqlite3.connect(bank) as db:
        assert db.execute("SELECT COUNT(*) FROM charges").fetchone()[0] == 1
