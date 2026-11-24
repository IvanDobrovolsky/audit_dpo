"""Tests of ledger.py: the cap, the stop file, the expiry and a cost above its reservation."""

import datetime as dt
import json

import pytest

from ledger import Ledger

LATER = dt.datetime.now(dt.UTC) + dt.timedelta(hours=1)


def ledger(path, cap, expires=LATER):
    return Ledger(path, cap, path.parent / "KILL", expires)


def test_ledger_caps_stops_and_counts_open_reservations(tmp_path):
    path = tmp_path / "ledger.jsonl"
    led = ledger(path, 1.0)
    assert led.reserve("a", 0.6) and not led.reserve("b", 0.6) and led.stopped == "cap"
    assert not led.reserve("c", 0.01)  # a refusal is final
    led.settle("a", 0.1, 0.6)
    again = ledger(path, 1.0)
    assert again.spent == pytest.approx(0.1) and again.held == pytest.approx(0) and again.reserve("b", 0.6)
    crashed = ledger(path, 1.0)  # b was never settled or released: it counts as spent
    assert crashed.committed == pytest.approx(0.7) and not crashed.reserve("c", 0.31)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["reserve", "settle", "release", "reserve"]
    assert set(rows[0]) == {"t_utc", "request_key", "kind", "usd"}


def test_ledger_refuses_after_the_stop_file_or_the_expiry(tmp_path):
    led = ledger(tmp_path / "l.jsonl", 1.0)
    assert led.reserve("a", 0.1)
    (tmp_path / "KILL").touch()
    assert not led.reserve("b", 0.1) and led.stopped == "stop_file"
    (tmp_path / "KILL").unlink()
    late = ledger(tmp_path / "l2.jsonl", 1.0, expires=dt.datetime.now(dt.UTC))
    assert not late.reserve("a", 0.1) and late.stopped == "expiry"


def test_a_cost_above_its_reservation_stops_the_run(tmp_path):
    led = ledger(tmp_path / "ledger.jsonl", 10.0)
    assert led.reserve("a", 0.1)
    led.settle("a", 0.1, 0.1)
    assert led.stopped is None and led.reserve("b", 0.1)
    led.settle("b", 0.25, 0.1)
    assert led.stopped == "cap" and not led.reserve("c", 0.01) and led.spent == pytest.approx(0.35)
    led.stop("halt")
    assert led.stopped == "cap"  # the first reason is kept
