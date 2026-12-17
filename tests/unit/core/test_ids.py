"""Tests for orqestra.core.ids."""

from __future__ import annotations

import threading
import time

import pytest

from orqestra.core import ids


def test_prefixed_format():
    value = ids.new_run_id()
    assert value.startswith("run_") and len(value) == 4 + 26
    assert ids.is_valid_id(value) and ids.is_valid_id(value, "run") and not ids.is_valid_id(value, "call")
    assert ids.id_prefix(value) == "run"


@pytest.mark.parametrize(
    "factory,prefix",
    [(ids.new_run_id, "run"), (ids.new_step_id, "step"), (ids.new_call_id, "call"), (ids.new_message_id, "msg"),
     (ids.new_request_id, "req"), (ids.new_approval_id, "appr"), (ids.new_session_id, "sess"),
     (ids.new_flow_id, "flow"), (ids.new_event_id, "evt")],
)
def test_factories(factory, prefix):
    assert factory().startswith(prefix + "_") and prefix in ids.ID_PREFIXES


@pytest.mark.parametrize("bad", ["", "Run", "1run", "a" * 17, "run_x", "with space", None, 5])
def test_bad_prefix_rejected(bad):
    with pytest.raises(ValueError):
        ids.new_id(bad)


def test_sortable_and_unique_in_one_burst():
    batch = [ids.new_run_id() for _ in range(5000)]
    assert batch == sorted(batch) and len(set(batch)) == 5000


def test_sorts_across_time():
    first = ids.new_id("run")
    time.sleep(0.01)
    assert ids.new_id("run") > first


def test_monotonic_when_clock_goes_backwards(monkeypatch):
    first = ids.new_id("run")
    monkeypatch.setattr(ids, "_now_ms", lambda: 1)
    second = ids.new_id("run")
    assert second > first


def test_thread_safe_uniqueness():
    out: list[str] = []
    lock = threading.Lock()

    def work():
        local = [ids.new_call_id() for _ in range(500)]
        with lock:
            out.extend(local)

    threads = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(set(out)) == 4000


def test_timestamp_roundtrip(monkeypatch):
    monkeypatch.setattr(ids, "_now_ms", lambda: 1_760_000_000_123)
    # push the process-wide clock forward so the patched time wins
    monkeypatch.setattr(ids, "_last_ms", 0)
    value = ids.new_id("run")
    assert ids.id_timestamp_ms(value) == 1_760_000_000_123


def test_inspection_rejects_garbage():
    for fn in (ids.id_prefix, ids.id_timestamp_ms):
        with pytest.raises(ValueError):
            fn("not-an-id")
    assert not ids.is_valid_id("run_ILOU" + "0" * 18)  # excluded Crockford letters


def test_trace_and_span_ids_follow_w3c():
    trace, span = ids.new_trace_id(), ids.new_span_id()
    assert len(trace) == 32 and len(span) == 16
    assert int(trace, 16) and int(span, 16) and trace == trace.lower()


def test_canonical_json_is_order_independent():
    assert ids.canonical_json({"b": 1, "a": [3, 2]}) == ids.canonical_json({"a": [3, 2], "b": 1})
    assert ids.canonical_json({"s": {2, 1}, "b": b"\x01"}) == '{"b":"01","s":[1,2]}'
    assert ids.canonical_json({"é": "ü"}) == '{"é":"ü"}'


def test_stable_hash():
    assert ids.stable_hash({"a": 1}) == ids.stable_hash({"a": 1}) != ids.stable_hash({"a": 2})
    assert len(ids.stable_hash("x", length=8)) == 8
    for bad in (0, 65):
        with pytest.raises(ValueError):
            ids.stable_hash("x", length=bad)


def test_idempotency_key_is_deterministic_and_sensitive():
    base = ids.idempotency_key("run_1", "send_money", {"to": "a", "amount": 5}, step=2)
    assert base == ids.idempotency_key("run_1", "send_money", {"amount": 5, "to": "a"}, step=2)
    assert base.startswith("idem_") and len(base) == 5 + 32
    variants = [
        ids.idempotency_key("run_2", "send_money", {"to": "a", "amount": 5}, step=2),
        ids.idempotency_key("run_1", "send_sms", {"to": "a", "amount": 5}, step=2),
        ids.idempotency_key("run_1", "send_money", {"to": "a", "amount": 6}, step=2),
        ids.idempotency_key("run_1", "send_money", {"to": "a", "amount": 5}, step=3),
        ids.idempotency_key("run_1", "send_money", {"to": "a", "amount": 5}, step=2, occurrence=1),
    ]
    assert len({base, *variants}) == 6
    assert ids.idempotency_key("r", "t") == ids.idempotency_key("r", "t", None)
