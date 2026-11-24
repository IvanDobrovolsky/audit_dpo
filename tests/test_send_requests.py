"""Tests of send_requests.py on a synthetic census with a fake transport; no network connection is opened."""

import dataclasses
import datetime as dt
import json

import pytest
from test_build_requests import CLEAN_GIT, build_census, make_pairs
from test_ledger import ledger
from test_openrouter import CLAUDE, answer

import approvals
import config
import openrouter as orr
import send_requests as sr

NOW = dt.datetime.now(dt.UTC)
STATUS_KEYS = {"t_utc", "reason", "approval", "git", "calls_done", "calls_left", "codes_by_judge", "spend"}
STATUS_KEYS |= {"latency", "projected_total_usd"}
N_REQUESTS = 14 * 3 * 2


@pytest.fixture
def census(monkeypatch, tmp_path):
    """A synthetic census built as if from a clean commit; returns its folder and texts."""
    run_dir, texts, _ = build_census(monkeypatch, tmp_path)
    return run_dir, texts


def approve(run_dir, name="01.json", **over):
    """Write a valid approval file, with fields replaced by ``over``."""
    m = json.loads((run_dir / "manifest.json").read_text())
    a = {"run_id": m["run_id"], "requests_sha256": m["requests_sha256"], "cap_usd": 1.0, "approved_by": "test"}
    a |= {
        "approved_utc": (NOW - dt.timedelta(minutes=5)).isoformat(),
        "expires_utc": (NOW + dt.timedelta(hours=2)).isoformat(),
    }
    (run_dir / "approvals").mkdir(exist_ok=True)
    (run_dir / "approvals" / name).write_text(json.dumps(a | over))
    return m


def fake_transport(posts, override=lambda body: None):
    """Return a transport that records each body and answers the slot holding [[good]] (else B), unless overridden."""
    by_model = {j.model: j for j in config.JUDGES.values()}

    def post(data):
        posts.append(data)
        body = json.loads(data)
        if reply := override(body):
            return reply
        slot_a = body["messages"][0]["content"].split("<response_A>")[1].split("</response_A>")[0]
        return answer(by_model[body["model"]], "A" if "[[good]]" in slot_a else "B", cost=2e-6)

    return post


def session(run_dir, transport):
    approval = approvals.load_approval(run_dir, approvals.check_build(run_dir), NOW)
    return sr.Session(run_dir, approval, transport)


def checkpoints(run_dir):
    return list(orr.read_jsonl(run_dir / "checkpoints.jsonl"))


def largest_reservation(run_dir):
    rows = orr.read_jsonl(run_dir / "requests.jsonl")
    return max(orr.reservation_usd(config.JUDGES[r["judge"]], r["user_bytes"]) for r in rows)


def run_with_retries(tmp_path, replies, cap=1.0, first=1):
    led = ledger(tmp_path / "ledger.jsonl", cap)
    lines, sleeps = [], []
    row = {"request_key": "k1", "judge": "claude", "user_bytes": 300}
    rec = sr.send_with_retries(row, b"{}", lambda data: next(replies), led, lines.append, first, sleeps.append)
    return rec, lines, sleeps, led


def test_api_errors_are_retried_and_every_attempt_is_settled(tmp_path):
    replies = iter([orr.Reply(429, {}, {"error": "rate"}), orr.Reply(None, {}, None, "ReadTimeout"), answer(CLAUDE)])
    rec, lines, sleeps, led = run_with_retries(tmp_path, replies, first=4)
    assert [x["attempt"] for x in lines] == [4, 5, 6] and [x["final"] for x in lines] == [False, False, True]
    assert rec["verdict"] == "A" and rec["code"] == orr.VALID and sleeps == [2.0, 4.0]
    reserved = orr.reservation_usd(CLAUDE, 300)
    assert led.spent == pytest.approx(reserved + 0.0001 * 1.055) and led.held == pytest.approx(0)
    want = {"request_key", "attempt", "t_start_utc", "t_end_utc", "http_status", "served_model", "served_provider"}
    want |= {"usage", "cost_usd", "text", "verdict", "code", "final", "error", "response_body", "headers"}
    assert set(rec) == want


def test_retries_end_after_max_attempts_and_never_follow_a_final_code(tmp_path):
    errors = iter([orr.Reply(503, {}, {"error": "x"})] * config.MAX_ATTEMPTS)
    rec, lines, _, _ = run_with_retries(tmp_path, errors)
    assert rec["code"] == orr.API_ERROR and len(lines) == config.MAX_ATTEMPTS and lines[-1]["final"]
    once = [
        (answer(CLAUDE, text="Both are fine."), orr.INVALID),
        (orr.Reply(422, {}, {"error": "x"}), orr.REJECTED),
        (answer(CLAUDE, provider="Other"), orr.HALT),
    ]
    for reply, code in once:
        rec, lines, _, _ = run_with_retries(tmp_path, iter([reply]))
        assert rec["code"] == code and len(lines) == 1 and rec["final"]


def test_retries_stop_when_the_ledger_refuses(tmp_path):
    reserved = orr.reservation_usd(CLAUDE, 300)
    timeouts = iter([orr.Reply(None, {}, None, "ReadTimeout")] * 3)
    rec, lines, _, led = run_with_retries(tmp_path, timeouts, 1.5 * reserved)
    assert rec is None and [x["final"] for x in lines] == [False] and led.stopped == "cap"
    pinned = {"model": CLAUDE.returned_models[0], "provider": CLAUDE.returned_provider}
    dear = orr.Reply(200, {}, pinned | {"choices": [], "usage": {"cost": 1.0}})
    rec, lines, sleeps, led = run_with_retries(tmp_path, iter([dear] * 2), cap=100.0)
    assert rec is None and len(lines) == 1 and sleeps == [] and led.stopped == "cap"  # no backoff wait either


def test_only_one_paid_run_at_a_time(tmp_path):
    with sr.paid_lock(tmp_path), pytest.raises(SystemExit, match="another paid run"), sr.paid_lock(tmp_path):
        pass
    with sr.paid_lock(tmp_path):
        pass  # free again


def test_cap_checkpoints_and_a_resume_after_an_edit_that_keeps_every_body(census, monkeypatch):
    run_dir, texts = census
    monkeypatch.setattr(sr, "CHECKPOINT_EVERY", 10)
    posts = []
    cap = largest_reservation(run_dir) + 3e-5  # about 14 calls' spend: one call at a time stops there
    approve(run_dir, cap_usd=cap)
    assert sr.send_open_requests(session(run_dir, fake_transport(posts)), texts, workers=1) == "cap"
    first = checkpoints(run_dir)
    assert first[-1]["reason"] == "cap" and 10 < first[-1]["calls_done"] < N_REQUESTS and len(first) > 1
    assert first[-1]["spend"]["ledger_usd"] <= cap and all(c["git"] == {"commit": "abc", "dirty": False} for c in first)
    m = json.loads((run_dir / "manifest.json").read_text())
    (run_dir / "manifest.json").write_text(json.dumps(m | {"code_sha256": {p: "0" * 64 for p in m["code_sha256"]}}))
    monkeypatch.setattr(config, "MAX_ATTEMPTS", 2)
    monkeypatch.setattr(sr.provenance, "git_state", lambda files=(): {**CLEAN_GIT, "commit": "def", "dirty": True})
    approve(run_dir, "02.json")
    assert sr.send_open_requests(session(run_dir, fake_transport(posts)), texts, workers=2) == "done"
    rows = checkpoints(run_dir)
    last = rows[-1]
    assert last["reason"] == "done" and last["calls_done"] == N_REQUESTS and last["calls_left"] == 0
    assert last["approval"]["file"] == "approvals/02.json" and last["approval"]["cap_usd"] == 1.0
    assert len(posts) == len(set(posts)) == N_REQUESTS  # nothing sent twice
    assert last["spend"]["reported_usd"] == pytest.approx(N_REQUESTS * 2e-6, abs=1e-6)
    assert last["spend"]["ledger_usd"] == pytest.approx(N_REQUESTS * 2e-6 * 1.055, abs=1e-6)
    assert last["projected_total_usd"] == pytest.approx(N_REQUESTS * 2e-6 * 1.055, abs=1e-4)
    assert last["codes_by_judge"] == {j: {"VALID": 28} for j in config.JUDGES}
    assert last["latency"]["p50_s"] is not None and last["git"] == {"commit": "def", "dirty": True}
    assert any(r["reason"] is None for r in rows)  # a checkpoint every CHECKPOINT_EVERY calls
    for r in rows:
        assert set(r) == STATUS_KEYS and set(r["spend"]) == {"ledger_usd", "reported_usd"}
        assert "verdict" not in json.dumps(r) and all(set(c) <= set(orr.CODES) for c in r["codes_by_judge"].values())
    raw = list(orr.read_jsonl(run_dir / "raw.jsonl"))
    assert len(raw) == N_REQUESTS and {r["verdict"] for r in raw} == {"A", "B"}
    assert sr.send_open_requests(session(run_dir, fake_transport(posts)), texts) == "done" and len(posts) == N_REQUESTS


def test_kill_file_stops_and_resume_never_spends_twice(census):
    run_dir, texts = census
    approve(run_dir)
    kill = config.RUNS / "KILL"
    posts = []
    killer = fake_transport(posts, lambda body: len(posts) == 20 and kill.touch())
    assert sr.send_open_requests(session(run_dir, killer), texts, workers=3) == "stop_file"
    assert checkpoints(run_dir)[-1]["reason"] == "stop_file" and len(posts) < N_REQUESTS
    assert sr.send_open_requests(session(run_dir, fake_transport(posts)), texts) == "stop_file"  # nothing is sent
    kill.unlink()
    assert sr.send_open_requests(session(run_dir, fake_transport(posts)), texts, workers=3) == "done"
    assert len(posts) == len(set(posts)) == N_REQUESTS
    assert sum(e["kind"] == "settle" for e in orr.read_jsonl(run_dir / "ledger.jsonl")) == N_REQUESTS
    assert ledger(run_dir / "ledger.jsonl", 1.0).committed == pytest.approx(N_REQUESTS * 2e-6 * 1.055)


def test_wrong_served_model_halts_and_resume_sends_it_again(census):
    run_dir, texts = census
    approve(run_dir)
    posts, gemini = [], config.JUDGES["gemini"]
    wrong = fake_transport(posts, lambda b: answer(gemini, model="other/model") if b["model"] == gemini.model else None)
    assert sr.send_open_requests(session(run_dir, wrong), texts, workers=1) == "halt"
    last = checkpoints(run_dir)[-1]
    assert last["reason"] == "halt" and last["codes_by_judge"]["gemini"] == {"HALT": 1}
    halted = [r for r in orr.read_jsonl(run_dir / "raw.jsonl") if r["code"] == "HALT"]
    assert len(halted) == 1 and halted[0]["final"] and halted[0]["served_model"] == "other/model"
    assert sr.send_open_requests(session(run_dir, fake_transport(posts)), texts) == "done"
    assert len(posts) == N_REQUESTS + 1 and checkpoints(run_dir)[-1]["codes_by_judge"]["gemini"] == {"VALID": 28}


def test_a_rejected_request_is_final_and_never_sent_again(census):
    run_dir, texts = census
    approve(run_dir)
    posts, claude = [], config.JUDGES["claude"].model
    refused = fake_transport(posts, lambda b: orr.Reply(400, {}, {"error": "x"}) if b["model"] == claude else None)
    assert sr.send_open_requests(session(run_dir, refused), texts) == "done"
    last = checkpoints(run_dir)[-1]
    assert last["codes_by_judge"]["claude"] == {"REJECTED": 28} and last["calls_left"] == 0
    assert sr.send_open_requests(session(run_dir, fake_transport(posts)), texts) == "done" and len(posts) == N_REQUESTS


def test_an_edit_that_changes_a_body_is_caught_before_it_is_sent(census, monkeypatch):
    run_dir, texts = census
    approve(run_dir)
    pins = config.JUDGES
    gemini = dataclasses.replace(pins["gemini"], max_tokens=300)
    monkeypatch.setattr(config, "JUDGES", {**pins, "gemini": gemini})
    posts = []
    with pytest.raises(ValueError, match="request body differs from the build"):
        sr.send_open_requests(session(run_dir, fake_transport(posts)), texts, workers=2)
    assert checkpoints(run_dir)[-1]["reason"] == "error"
    assert not any(json.loads(p)["model"] == gemini.model for p in posts)
    key = next(iter(texts))
    changed = {**texts, key: (texts[key][0] + " changed", *texts[key][1:])}
    monkeypatch.setattr(config, "JUDGES", pins)
    with pytest.raises(ValueError, match="user message differs from the build"):
        sr.send_open_requests(session(run_dir, fake_transport(posts)), changed, workers=2)


def test_main_runs_the_census_with_the_key_and_writes_no_key(census, monkeypatch):
    run_dir, _ = census
    approve(run_dir)
    posts = []
    monkeypatch.setattr(sr.ultrafeedback, "load_ranked_pairs", lambda: (make_pairs(), {}))
    monkeypatch.setattr(sr.openrouter, "read_key", lambda: "sk-or-v1-testkeynotreal0000")
    monkeypatch.setattr(sr.openrouter, "http_transport", lambda key: fake_transport(posts))
    assert sr.main() == 0 and len(posts) == N_REQUESTS and checkpoints(run_dir)[-1]["reason"] == "done"
    assert not any("testkeynotreal" in p.read_text() for p in run_dir.rglob("*") if p.is_file())
