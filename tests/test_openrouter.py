"""Ledger, raw log, response interpretation and dispatch, with a fake HTTP function (no network)."""

import json

import pytest

from dpoaudit import openrouter, parse

PINS = openrouter.load_pins()


def ok_response(pin, text="A", finish="stop", provider=None, model=None, cost=0.0001, logprobs=None):
    choice = {"message": {"content": text}, "finish_reason": finish}
    if logprobs is not None:
        choice["logprobs"] = logprobs
    return {
        "id": "gen-1",
        "provider": pin.returned_provider if provider is None else provider,
        "model": pin.returned_models[0] if model is None else model,
        "choices": [choice],
        "usage": {"prompt_tokens": 100, "completion_tokens": 1, "cost": cost},
    }


def make_req(key="k1", model="claude"):
    body = openrouter.request_body(PINS[model], "sys", "user text")
    return {
        "request_key": key,
        "run_id": "t",
        "stage": "1a",
        "replicate": 1,
        "model": model,
        "prompt_id": "pairwise_main",
        "condition": "plain",
        "set": "RB2",
        "stratum": "RB2_Focus",
        "item_key": "rb2:Focus:1",
        "order": "o1",
        "payload_sha256": "p",
        "body": body,
    }


def test_pins_and_bodies_follow_constants():
    assert set(PINS) == {"claude", "gemini", "llama33", "llama4scout"}
    claude = openrouter.request_body(PINS["claude"], "s", "u")
    assert "temperature" not in claude  # no Haiku 5.5 endpoint accepts it (constants.yaml)
    assert claude["provider"]["only"] == ["amazon-bedrock"] and claude["provider"]["allow_fallbacks"] is False
    assert claude["provider"]["zdr"] is True and claude["provider"]["data_collection"] == "deny"
    gemini = openrouter.request_body(PINS["gemini"], "s", "u")
    assert gemini["temperature"] == 0 and gemini["reasoning"] == {"effort": "minimal"} and gemini["max_tokens"] == 256
    llama = openrouter.request_body(PINS["llama33"], "s", "u")
    assert llama["logprobs"] is True and llama["top_logprobs"] == 20 and llama["provider"]["quantizations"] == ["fp8"]
    scout = openrouter.request_body(PINS["llama4scout"], "s", "u")
    assert "logprobs" not in scout and scout["provider"]["quantizations"] == ["fp8"]


def test_worst_case_bounds_the_point_cost():
    pin = PINS["llama33"]
    body = openrouter.request_body(pin, "s" * 10, "u" * 1000)
    worst = openrouter.worst_case_usd(pin, body)
    assert worst > openrouter.cost_usd(pin, 1010, pin.max_tokens)


def test_ledger_refuses_past_cap_and_on_kill(tmp_path):
    led = openrouter.Ledger(tmp_path / "ledger.jsonl", cap_usd=1.0, kill_files=[tmp_path / "KILL"])
    assert led.reserve("a", 0.6)
    assert not led.reserve("b", 0.6)  # 0.6 reserved + 0.6 > 1.0
    led.settle("a", 0.1)
    assert led.reserve("b", 0.6)
    (tmp_path / "KILL").touch()
    assert not led.reserve("c", 0.01)


def test_ledger_reload_counts_unsettled_reservations_as_spent(tmp_path):
    path = tmp_path / "ledger.jsonl"
    led = openrouter.Ledger(path, cap_usd=1.0)
    led.reserve("a", 0.5)
    led.settle("a", 0.2)
    led.reserve("b", 0.3)  # never settled: a crash
    again = openrouter.Ledger(path, cap_usd=1.0)
    assert again.spent == pytest.approx(0.5)
    assert not again.reserve("c", 0.6)


def test_interpret_codes():
    pin = PINS["claude"]
    assert openrouter.interpret(pin, 200, ok_response(pin))["parse_code"] == parse.VALID_STRICT
    wrong = openrouter.interpret(pin, 200, ok_response(pin, provider="Anthropic"))
    assert wrong["parse_code"] == parse.HALT and "wrong provider" in wrong["halt"]
    assert openrouter.interpret(pin, 200, ok_response(pin, model="anthropic/other"))["parse_code"] == parse.HALT
    assert openrouter.interpret(pin, 402, {"error": "limit"})["parse_code"] == parse.HALT
    assert openrouter.interpret(pin, 404, {"error": "no endpoints"})["parse_code"] == parse.HALT
    assert openrouter.interpret(pin, 200, ok_response(pin, finish="length"))["parse_code"] == parse.INVALID
    assert openrouter.interpret(pin, 200, ok_response(pin, text=""))["parse_code"] == parse.INVALID
    assert openrouter.interpret(pin, 200, ok_response(pin, text="A or B"))["parse_code"] == parse.INVALID
    assert openrouter.interpret(pin, None, None, "ReadTimeout")["parse_code"] == parse.API_ERROR
    assert openrouter.interpret(pin, 500, {"error": "x"})["parse_code"] == parse.API_ERROR


def test_first_token_logprobs_greedy_and_margin():
    lp = {
        "content": [
            {
                "token": "A",
                "logprob": -0.1,
                "top_logprobs": [{"token": "A", "logprob": -0.1}, {"token": "B", "logprob": -2.4}],
            }
        ]
    }
    out = openrouter.first_token_logprobs({"logprobs": lp})
    assert out["greedy"] is True and out["margin_ab"] == pytest.approx(2.3)
    lp["content"][0]["logprob"] = -2.4
    lp["content"][0]["token"] = "B"
    assert openrouter.first_token_logprobs({"logprobs": lp})["greedy"] is False
    assert openrouter.first_token_logprobs({})["greedy"] is None


def test_send_one_retries_transport_logs_every_attempt_and_settles(tmp_path):
    pin = PINS["claude"]
    replies = iter(
        [
            (429, {}, {"error": "rate"}, None),
            (200, {"content-type": "application/json"}, ok_response(pin, cost=0.001), None),
        ]
    )
    led = openrouter.Ledger(tmp_path / "ledger.jsonl", cap_usd=1.0)
    log = openrouter.RawLog(tmp_path / "raw.jsonl")
    rec = openrouter.send_one(make_req(), pin, lambda body: next(replies), led, log, sleep=lambda s: None)
    lines = openrouter.read_jsonl(tmp_path / "raw.jsonl")
    assert [x["attempt"] for x in lines] == [1, 2] and [x["final"] for x in lines] == [False, True]
    assert rec["verdict"] == "A" and rec["returned_provider"] == "Amazon Bedrock"
    assert rec["request_body_sha256"] and rec["response_body_sha256"]
    assert led.spent == pytest.approx(0.001 * (1 + openrouter.fee())) and led.reserved == pytest.approx(0)


def test_send_one_refused_by_ledger_sends_nothing(tmp_path):
    calls = []
    led = openrouter.Ledger(tmp_path / "ledger.jsonl", cap_usd=0.0)
    rec = openrouter.send_one(
        make_req(), PINS["claude"], lambda b: calls.append(b), led, openrouter.RawLog(tmp_path / "raw.jsonl")
    )
    assert rec is None and calls == []


def test_dispatch_halts_on_wrong_provider_and_resumes_by_key(tmp_path):
    pin = PINS["claude"]
    reqs = [make_req(f"k{i}") for i in range(5)]
    led = openrouter.Ledger(tmp_path / "ledger.jsonl", cap_usd=1.0)
    log = openrouter.RawLog(tmp_path / "raw.jsonl")
    res = openrouter.dispatch(
        reqs, PINS, lambda b: (200, {}, ok_response(pin, provider="Other"), None), led, log, workers=1
    )
    assert res.halted and res.sent == 1 and res.codes == {parse.HALT: 1}
    # HALT records are resent on resume; good answers are not
    res2 = openrouter.dispatch(reqs, PINS, lambda b: (200, {}, ok_response(pin), None), led, log, workers=2)
    assert res2.sent == 5 and not res2.halted
    res3 = openrouter.dispatch(reqs, PINS, lambda b: pytest.fail("must not send"), led, log, workers=2)
    assert res3.skipped_done == 5 and res3.sent == 0


def test_raw_log_never_contains_the_key(tmp_path):
    log = openrouter.RawLog(tmp_path / "raw.jsonl", secrets=["sk-secret-value"])
    with pytest.raises(RuntimeError):
        log.append({"x": "header Bearer sk-secret-value"})
    with pytest.raises(RuntimeError):
        log.append({"x": "sk-or-v1-abcdefghijk"})
    assert not (tmp_path / "raw.jsonl").exists()
    assert openrouter.filter_headers([("Authorization", "Bearer x"), ("Content-Type", "json")]) == {
        "content-type": "json"
    }


def test_caller_refuses_without_spend_flag():
    with pytest.raises(RuntimeError):
        openrouter.OpenRouterCaller(spend_ok=False)


def test_body_has_no_key_material():
    body = json.dumps(openrouter.request_body(PINS["llama33"], "s", "u"))
    assert "Bearer" not in body and "Authorization" not in body
