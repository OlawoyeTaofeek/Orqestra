"""The examples run as written. The model is scripted, so this is free and needs no key."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import orqestra as oq
from orqestra.testing import FakeProvider, Reply

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))
ORDER = (
    '{"customer": "Chidi", "items": [{"name": "rice", "quantity": 2, "unit_price_ngn": 85000}, '
    '{"name": "indomie", "quantity": 3, "unit_price_ngn": 12500}], "delivery_area": "Yaba", "mood": "happy"}'
)
REFUND = [
    Reply.tool("lookup_order", order_id="ORD-1001"),
    Reply.tool("refund", order_id="ORD-1001", amount_ngn=25000),
    "All done.",
]
PAYOUT = Reply.tool("pay_supplier", invoice="INV-77", account="0123456789", amount_ngn=150_000)
SCRIPTS: dict[str, tuple[list[Any], str]] = {
    "01_basic_chat": (["An API lets programs talk.", "Nice to meet you!", "You sell shoes."], "You sell shoes."),
    "02_streaming": (["Prices fall after harvest."], "Prices fall after harvest."),
    "03_typed_output": ([ORDER], "Chidi, Yaba: NGN 207,500"),
    "04_tools_with_approval": (REFUND, "NGN 25,000 refunded for ORD-1001"),
    "05_routing_and_budget": (["Jollof", "Ugali", "Waakye"], "Stopped: Budget"),
    "06_payments_never_twice": ([PAYOUT, "Paid.", PAYOUT, "Already paid."], "Transfers at the bank: 1\nPayments given back instead of sent again: 1"),
}


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"example_{name}", ROOT / "examples" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def scripted(replies: list[Any]) -> oq.LLM:
    fake = FakeProvider(replies, prices=oq.catalog.Price(input=0.15, output=0.6))  # priced, so budgets can be kept
    return oq.LLM("fake:m", providers={"fake": fake}, settings=oq.Settings())


def test_every_example_has_a_script_here() -> None:
    assert [path.stem for path in EXAMPLES] == sorted(SCRIPTS)


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_the_example_runs(name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    replies, expected = SCRIPTS[name]
    monkeypatch.setattr("builtins.input", lambda _question: "y")
    load(name).main(scripted(replies))

    assert expected in capsys.readouterr().out


def test_a_refused_refund_does_not_happen(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("builtins.input", lambda _question: "n")
    load("04_tools_with_approval").main(scripted(REFUND))

    assert "refunded" not in capsys.readouterr().out


@pytest.mark.parametrize("page", ["README.md", "docs/quickstart.md"])
def test_the_code_in_the_docs_uses_names_that_exist(page: str) -> None:
    """Every ``oq.<name>`` in a Python block must be public today (a moved name would raise)."""
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / page).read_text(encoding="utf-8"), re.DOTALL)
    assert blocks

    for block in blocks:
        compile(block, page, "exec")

        for dotted in re.findall(r"\boq\.([\w.]+)", block):
            value: Any = oq

            for part in dotted.rstrip(".").split("."):
                value = getattr(value, part)
