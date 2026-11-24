"""Tests of the OpenRouter pins, ledger, raw log and dispatch, with a fake HTTP function."""

import pytest

from panel import openrouter, parse

PINS = openrouter.load_pins()


def ok_response(pin, text="A", finish="stop", provider=None, model=None, cost=0.0001):
    return {
        "id": "gen-1",
        "provider": pin.returned_provider if provider is None else provider,
        "model": pin.returned_models[0] if model is None else model,
        "choices": [{"message": {"content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 1, "cost": cost},
    }


def make_req(key="k1", judge="claude"):
    body = openrouter.request_body(PINS[judge], "user text")
    return {
        "request_key": key,
        "run_id": "t",
        "set": "census",
        "replicate": 1,
        "judge": judge,
        "prompt_id": "pairwise_main",
        "item_key": "uf:1",
        "order": "o1",
        "payload_sha256": "p",
        "body": body,
    }


def test_pins_and_bodies_follow_constants():
    claude = openrouter.request_body(PINS["claude"], "u")
    assert claude["messages"] == [{"role": "user", "content": "u"}]
    assert "temperature" not in claude  # no Haiku 5.5 endpoint accepts it
    assert claude["provider"]["only"] == ["amazon-bedrock"] and claude["provider"]["allow_fallbacks"] is False
    assert claude["provider"]["zdr"] is True and claude["provider"]["data_collection"] == "deny"
    gemini = openrouter.request_body(PINS["gemini"], "u")
    assert gemini["temperature"] == 0 and gemini["reasoning"] == {"effort": "minimal"} and gemini["max_tokens"] == 256
    llama = openrouter.request_body(PINS["llama33"], "u")
    assert llama["logprobs"] is True and llama["top_logprobs"] == 20 and llama["provider"]["quantizations"] == ["fp8"]


def test_ledger_refuses_past_cap_and_on_kill(tmp_path):
    led = openrouter.Ledger(tmp_path / "ledger.jsonl", cap_usd=1.0, kill_files=[tmp_path / "KILL"])
    assert led.reserve("a", 0.6)
    assert not led.reserve("b", 0.6)  # 0.6 reserved + 0.6 > 1.0
    led.settle("a", 0.1)
    assert led.reserve("b", 0.6)
    (tmp_path / "KILL").touch()
    assert not led.reserve("c", 0.01) and led.stop_reason() == "kill file present"
    for cap in (float("nan"), float("inf"), -1.0):  # a NaN cap is never reached
        with pytest.raises(ValueError, match="finite"):
            openrouter.Ledger(tmp_path / "bad.jsonl", cap_usd=cap)


def test_ledger_reload_counts_unsettled_reservations_as_spent(tmp_path):
    path = tmp_path / "ledger.jsonl"
    led = openrouter.Ledger(path, cap_usd=1.0)
    led.reserve("a", 0.5)
    led.settle("a", 0.2)
    led.reserve("b", 0.3)  # never settled: a crash
    again = openrouter.Ledger(path, cap_usd=1.0)
    assert again.spent == pytest.approx(0.5) and not again.reserve("c", 0.6)
    # a later session's settle releases only its own reservation, so the crashed one still counts
    again.reserve("b", 0.3)
    again.settle("b", 0.01)
    assert openrouter.Ledger(path, cap_usd=1.0).spent == pytest.approx(0.51)


def test_interpret_codes():
    pin = PINS["claude"]
    assert openrouter.interpret(pin, 200, ok_response(pin))["parse_code"] == parse.VALID_STRICT
    wrong = openrouter.interpret(pin, 200, ok_response(pin, provider="Anthropic"))
    assert wrong["parse_code"] == parse.HALT and "wrong provider" in wrong["halt"]
    assert openrouter.interpret(pin, 200, ok_response(pin, model="anthropic/other"))["parse_code"] == parse.HALT
    for status in (401, 402, 403, 404):  # every later call would fail the same way
        assert openrouter.interpret(pin, status, {"error": "x"})["parse_code"] == parse.HALT
    assert openrouter.interpret(pin, 200, ok_response(pin, finish="length"))["parse_code"] == parse.INVALID
    assert openrouter.interpret(pin, 200, ok_response(pin, text=""))["parse_code"] == parse.INVALID
    assert openrouter.interpret(pin, 200, ok_response(pin, text="A or B"))["parse_code"] == parse.INVALID
    assert openrouter.interpret(pin, None, None, "ReadTimeout")["parse_code"] == parse.API_ERROR
    assert openrouter.interpret(pin, 500, {"error": "x"})["parse_code"] == parse.API_ERROR
    assert openrouter.interpret(pin, 200, {**ok_response(pin), "choices": []})["parse_code"] == parse.API_ERROR
    # null content on a billed answer is final, so resume never sends it again
    filtered = ok_response(pin, text=None, finish="content_filter")
    assert openrouter.interpret(pin, 200, filtered)["parse_code"] == parse.REFUSAL
    assert openrouter.interpret(pin, 200, ok_response(pin, text=None))["parse_code"] == parse.INVALID
    assert parse.REFUSAL not in openrouter.RESENDABLE_CODES and parse.INVALID not in openrouter.RESENDABLE_CODES
    llama = PINS["llama33"]
    answer = ok_response(llama)
    tops = [{"token": "A", "logprob": -0.1}, {"token": " B", "logprob": -2.4}]
    answer["choices"][0]["logprobs"] = {"content": [{"token": "A", "logprob": -0.1, "top_logprobs": tops}]}
    first = openrouter.interpret(llama, 200, answer)["logprobs_first"]
    assert first == {"first_token": "A", "greedy": True, "margin_ab": pytest.approx(2.3)}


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
    assert led.spent == pytest.approx(0.001 * (1 + openrouter.fee())) and led.reserved == pytest.approx(0)


def test_send_one_reserves_again_before_retrying_a_timeout(tmp_path):
    # a timed-out attempt may have been billed, so its worst case is kept and the retry reserves another
    pin = PINS["claude"]
    req = make_req()
    worst = openrouter.worst_case_usd(pin, req["body"])
    replies = iter([(None, {}, None, "ReadTimeout"), (200, {}, ok_response(pin, cost=0.001), None)])
    led = openrouter.Ledger(tmp_path / "ledger.jsonl", cap_usd=1.0)
    rec = openrouter.send_one(
        req, pin, lambda b: next(replies), led, openrouter.RawLog(tmp_path / "raw.jsonl"), sleep=lambda s: None
    )
    assert rec["reserved_usd"] == pytest.approx(2 * worst)
    assert led.spent == pytest.approx(worst + 0.001 * (1 + openrouter.fee())) and led.reserved == pytest.approx(0)
    # Room for one worst case only: the retry is refused and the attempt stays non-final, so resume resends it.
    tight = openrouter.Ledger(tmp_path / "tight.jsonl", cap_usd=1.5 * worst)
    log = openrouter.RawLog(tmp_path / "raw2.jsonl")
    assert (
        openrouter.send_one(req, pin, lambda b: (None, {}, None, "ReadTimeout"), tight, log, sleep=lambda s: None)
        is None
    )
    assert [r["final"] for r in openrouter.read_jsonl(tmp_path / "raw2.jsonl")] == [False]
    assert openrouter.done_keys(tmp_path / "raw2.jsonl") == set()


def test_dispatch_halts_on_wrong_provider_and_resumes_by_key(tmp_path):
    pin = PINS["claude"]
    reqs = [make_req(f"k{i}") for i in range(5)]
    led = openrouter.Ledger(tmp_path / "ledger.jsonl", cap_usd=1.0)
    log = openrouter.RawLog(tmp_path / "raw.jsonl")
    res = openrouter.dispatch(
        reqs, PINS, lambda b: (200, {}, ok_response(pin, provider="Other"), None), led, log, workers=1
    )
    assert res.halted and res.sent == 1 and res.codes == {parse.HALT: 1}
    # Resume resends HALT records but not answers.
    res2 = openrouter.dispatch(reqs, PINS, lambda b: (200, {}, ok_response(pin), None), led, log, workers=2)
    assert res2.sent == 5 and not res2.halted
    res3 = openrouter.dispatch(iter(reqs), PINS, lambda b: pytest.fail("must not send"), led, log, workers=2)
    assert res3.skipped_done == 5 and res3.sent == 0


def test_dispatch_streams_a_generator_and_stops_at_the_cap(tmp_path):
    pin = PINS["claude"]
    body = make_req()["body"]
    worst = openrouter.worst_case_usd(pin, body)
    # the reservation covers a call billed at one token per byte with the longest completion
    assert worst > openrouter.cost_usd(pin, openrouter.body_text_bytes(body), pin.max_tokens)
    led = openrouter.Ledger(tmp_path / "ledger.jsonl", cap_usd=3.5 * worst)
    log = openrouter.RawLog(tmp_path / "raw.jsonl")
    made, posts = [], []

    def gen():
        for i in range(1000):
            made.append(i)
            yield make_req(f"k{i}")

    def post(b):
        posts.append(b)
        return 200, {}, ok_response(pin, cost=worst / (1 + openrouter.fee())), None

    res = openrouter.dispatch(gen(), PINS, post, led, log, workers=1)
    assert res.halted == "ledger cap reached" and res.sent == 3 and res.refused_by_ledger == 1
    assert len(posts) == 3  # the refused request sends nothing
    assert len(made) < 1000  # the generator was not drained
    assert led.spent <= led.cap_usd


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


@pytest.mark.parametrize("body", ["<html>bad gateway</html>", [1, 2]])
def test_dispatch_halts_and_logs_a_200_body_that_is_not_an_object(tmp_path, body):
    worst = openrouter.worst_case_usd(PINS["claude"], make_req()["body"])
    led = openrouter.Ledger(tmp_path / "ledger.jsonl", cap_usd=1.0)
    log = openrouter.RawLog(tmp_path / "raw.jsonl")
    res = openrouter.dispatch([make_req()], PINS, lambda b: (200, {}, body, None), led, log, workers=1)
    assert res.halted == "HTTP 200 body is not a JSON object"
    assert [r["response_body"] for r in openrouter.read_jsonl(log.path)] == [body]
    assert led.spent == pytest.approx(worst) and led.reserved == 0  # it may have been billed


def test_send_one_logs_a_nan_in_the_response_and_settles_a_finite_cost(tmp_path):
    pin = PINS["claude"]
    led = openrouter.Ledger(tmp_path / "ledger.jsonl", cap_usd=1.0)
    log = openrouter.RawLog(tmp_path / "raw.jsonl")
    reply = (200, {}, ok_response(pin, cost=float("nan")), None)
    assert openrouter.send_one(make_req(), pin, lambda b: reply, led, log)["verdict"] == "A"
    assert openrouter.read_jsonl(log.path)[0]["response_body"]["usage"]["cost"] == "NaN"
    assert led.spent == pytest.approx(openrouter.cost_usd(pin, 100, 1)) and led.reserved == 0


def test_raw_log_keeps_a_lone_surrogate(tmp_path):
    log = openrouter.RawLog(tmp_path / "raw.jsonl")
    log.append({"text": "A\ud83d"})
    assert openrouter.read_jsonl(log.path)[0]["text"] == "A\ud83d"
