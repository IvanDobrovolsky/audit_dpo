"""Tests of ledger.py: the cap, the stop file, the expiry and a cost above its reservation."""

import datetime as dt
import json

import pytest

from ledger import Ledger


def test_ledger_caps_stops_and_counts_open_reservations(tmp_path):
    path = tmp_path / "ledger.jsonl"
    led = Ledger(path, 1.0)
    assert led.reserve("a", 0.6) and not led.reserve("b", 0.6) and led.stopped == "cap"
    assert not led.reserve("c", 0.01)  # a refusal is final
    led.settle("a", 0.1, 0.6)
    again = Ledger(path, 1.0)
    assert again.spent == pytest.approx(0.1) and again.held == pytest.approx(0) and again.reserve("b", 0.6)
    crashed = Ledger(path, 1.0)  # b was never settled or released: it counts as spent
    assert crashed.committed == pytest.approx(0.7) and not crashed.reserve("c", 0.31)
    kinds = [json.loads(line)["kind"] for line in path.read_text().splitlines()]
    assert kinds == ["reserve", "settle", "release", "reserve"]
    assert set(json.loads(path.read_text().splitlines()[0])) == {"t_utc", "request_key", "kind", "usd"}
    for cap in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError, match="finite"):
            Ledger(tmp_path / "bad.jsonl", cap)


def test_ledger_refuses_after_the_stop_file_or_the_expiry(tmp_path):
    stop = tmp_path / "KILL"
    clock = [dt.datetime(2026, 11, 24, tzinfo=dt.UTC)]
    expires = clock[0] + dt.timedelta(hours=1)
    led = Ledger(tmp_path / "l.jsonl", 1.0, stop, expires, lambda: clock[0])
    assert led.reserve("a", 0.1)
    stop.touch()
    assert not led.reserve("b", 0.1) and led.stopped == "stop_file"
    stop.unlink()
    late = Ledger(tmp_path / "l2.jsonl", 1.0, stop, expires, lambda: clock[0])
    clock[0] = expires
    assert not late.reserve("a", 0.1) and late.stopped == "expiry"


def test_a_cost_above_its_reservation_stops_the_run(tmp_path):
    led = Ledger(tmp_path / "ledger.jsonl", 10.0)
    assert led.reserve("a", 0.1)
    led.settle("a", 0.1, 0.1)
    assert led.stopped is None and led.reserve("b", 0.1)
    led.settle("b", 0.25, 0.1)
    assert led.stopped == "cap" and not led.reserve("c", 0.01) and led.spent == pytest.approx(0.35)
    led.stop("halt")
    assert led.stopped == "cap"  # the first reason is kept
