"""Tests of openrouter.py with fake transports; no network connection is opened."""

import json
import socket

import httpx
import pytest

from experiment_01_judge_panel import config, openrouter

CLAUDE, GEMINI, LLAMA = config.JUDGES["claude"], config.JUDGES["gemini"], config.JUDGES["llama"]
FIELDS = ["code", "verdict", "text", "cost_usd", "usage", "served_model", "served_provider", "http_status", "error"]
FIELDS += ["response"]


def answer(judge, text="A", model=None, provider=None, usage=None):
    """Return an HTTP 200 reply from the pinned endpoint."""
    body = {
        "id": "gen-1",
        "model": judge.returned_models[0] if model is None else model,
        "provider": judge.returned_provider if provider is None else provider,
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 1, "cost": 0.0001} if usage is None else usage,
    }
    return openrouter.Reply(200, body)


def test_no_test_can_open_a_network_connection():
    with pytest.raises(AssertionError, match="network"):
        socket.create_connection(None)  # the real function would fail on None before connecting
    with socket.socket() as s, pytest.raises(AssertionError, match="network"):
        s.connect(None)


def test_request_bodies_follow_the_pins():
    claude = openrouter.request_body(CLAUDE, "u")
    assert claude["messages"] == [{"role": "user", "content": "u"}]  # one user message, no system message
    assert "temperature" not in claude and "seed" not in claude and claude["reasoning"] == {"enabled": False}
    p = claude["provider"]
    assert p["only"] == ["amazon-bedrock"] and p["allow_fallbacks"] is False and p["require_parameters"] is True
    assert p["zdr"] is True and p["data_collection"] == "deny" and "quantizations" not in p
    assert p["max_price"] == {"prompt": "0.1", "completion": "0.5"}  # the strings of the 2026-11-10 calls
    assert claude["usage"] == {"include": True} and claude["max_tokens"] == 16
    gemini = openrouter.request_body(GEMINI, "u")
    assert gemini["temperature"] == 0 and gemini["seed"] == 20261002 and gemini["reasoning"] == {"effort": "minimal"}
    assert gemini["max_tokens"] == 256
    llama = openrouter.request_body(LLAMA, "u")
    assert llama["logprobs"] is True and llama["top_logprobs"] == 20 and llama["provider"]["quantizations"] == ["fp8"]
    assert llama["top_k"] == 0 and llama["repetition_penalty"] == 1 and "reasoning" not in llama
    assert llama["provider"]["max_price"] == {"prompt": "0.2", "completion": "0.52"}
    assert json.loads(json.dumps(llama)) == llama


@pytest.mark.parametrize(
    "text,letter",
    [("A", "A"), ("B", "B"), (" A. ", "A"), ("B.\n", "B"), ("a", None), ("A or B", None), ("**A**", None)]
    + [("Answer: A", None), ("A)", None), ("", None), (None, None), (["A"], None), ("AB", None), ("A..", None)],
)
def test_verdict_rule_is_strict(text, letter):
    assert openrouter.verdict_from_text(text) == letter


def choice_error(judge, fields):
    """Return a reply from the pinned endpoint whose only choice carries an error."""
    reply = answer(judge)
    reply.body["choices"][0].update(fields)
    return reply


def no_choices(model, provider="Amazon Bedrock"):
    return openrouter.Reply(200, {"model": model, "provider": provider, "choices": []})


@pytest.mark.parametrize(
    "reply,code",
    [
        (answer(CLAUDE), openrouter.VALID),
        (answer(CLAUDE, text="I prefer A"), openrouter.INVALID),
        (answer(CLAUDE, text=None), openrouter.INVALID),
        (answer(CLAUDE, text=["A"]), openrouter.INVALID),
        (answer(CLAUDE, provider="Anthropic"), openrouter.HALT),
        (answer(CLAUDE, model="anthropic/claude-other"), openrouter.HALT),
        (no_choices(CLAUDE.returned_models[1]), openrouter.API_ERROR),
        (no_choices("anthropic/claude-other"), openrouter.HALT),  # the pin is checked before the choices
        (no_choices(CLAUDE.returned_models[0], provider="Other"), openrouter.HALT),
        (openrouter.Reply(200, {"error": {"code": 502}}), openrouter.HALT),
        (openrouter.Reply(200, "<html>bad gateway</html>"), openrouter.HALT),
        (openrouter.Reply(None, None, "ReadTimeout"), openrouter.API_ERROR),
        (choice_error(CLAUDE, {"finish_reason": "error"}), openrouter.API_ERROR),
        (choice_error(CLAUDE, {"error": {"code": 502}}), openrouter.API_ERROR),
    ]
    + [(openrouter.Reply(s, {"error": "x"}), openrouter.REJECTED) for s in (400, 413, 422)]
    + [(openrouter.Reply(s, {"error": "x"}), openrouter.HALT) for s in (401, 402, 403, 404, 302, 409)]
    + [(openrouter.Reply(s, {"error": "x"}), openrouter.API_ERROR) for s in (408, 429, 500, 502, 503, 599)],
)
def test_reply_codes(reply, code):
    out = openrouter.read_reply(CLAUDE, reply)
    assert out["code"] == code and list(out) == FIELDS
    assert (out["verdict"] is not None) == (code == openrouter.VALID)
    assert (out["error"] is None) == (code in (openrouter.VALID, openrouter.INVALID))
    assert out["response"] == reply.body and out["http_status"] == reply.status
    if code in (openrouter.VALID, openrouter.INVALID):
        assert out["verdict"] == openrouter.verdict_from_text(out["text"])


def test_cost_is_the_reported_cost_else_the_tokens_at_the_pinned_prices():
    assert openrouter.cost_usd(CLAUDE, answer(CLAUDE)) == 0.0001
    tokens = {"prompt_tokens": 1000, "completion_tokens": 4, "cost": None}
    assert openrouter.cost_usd(CLAUDE, answer(CLAUDE, usage=tokens)) == pytest.approx((1000 * 0.1 + 4 * 0.5) / 1e6)
    assert openrouter.cost_usd(CLAUDE, answer(CLAUDE, usage={"cost": float("nan")})) == 0
    assert (
        openrouter.cost_usd(CLAUDE, openrouter.Reply(500, {"usage": {"cost": 1.0}})) == 0
    )  # an HTTP error is not billed
    assert openrouter.cost_usd(CLAUDE, openrouter.Reply(None, None, "ReadTimeout")) == 0
    assert openrouter.number(True) is None and openrouter.number(-1) is None and openrouter.number(3) == 3.0


def attempts_at(replies, wait=None):
    """Return the logged fields of each attempt at one Claude call, the backoff waits and the bodies sent."""
    waits, bodies = [], []

    def transport(body):
        bodies.append(body)
        return next(replies)

    lines = list(openrouter.send_with_retries(CLAUDE, "u", transport, wait or waits.append))
    return lines, waits, bodies


def test_api_errors_are_retried_with_backoff():
    replies = iter(
        [openrouter.Reply(429, {"error": "rate"}), openrouter.Reply(None, None, "ReadTimeout"), answer(CLAUDE)]
    )
    lines, waits, bodies = attempts_at(replies)
    assert [x["code"] for x in lines] == [openrouter.API_ERROR, openrouter.API_ERROR, openrouter.VALID] and waits == [
        2.0,
        4.0,
    ]
    assert bodies == [openrouter.request_body(CLAUDE, "u")] * 3 and all(list(x) == ["t_utc", *FIELDS] for x in lines)


def test_retries_end_after_max_attempts_and_never_follow_a_final_code():
    lines, waits, _ = attempts_at(iter([openrouter.Reply(503, {"error": "x"})] * config.MAX_ATTEMPTS))
    assert len(lines) == config.MAX_ATTEMPTS and len(waits) == config.MAX_ATTEMPTS - 1
    assert max(waits) == config.MAX_WAIT_S
    once = [
        (answer(CLAUDE, text="Both are fine."), openrouter.INVALID),
        (openrouter.Reply(422, {"error": "x"}), openrouter.REJECTED),
        (answer(CLAUDE, provider="Other"), openrouter.HALT),
    ]
    for reply, code in once:
        lines, waits, _ = attempts_at(iter([reply]))
        assert [x["code"] for x in lines] == [code] and waits == []


def test_a_stop_during_the_backoff_ends_the_retries():
    lines, _, bodies = attempts_at(iter([openrouter.Reply(503, {})] * 3), wait=lambda seconds: True)
    assert len(lines) == len(bodies) == 1


def test_read_api_key_from_env_or_file_and_refuse_without(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(config, "KEY_FILE", str(tmp_path / "missing"))
    monkeypatch.setenv(config.KEY_ENV, " test-key-from-env\n")
    assert openrouter.read_api_key() == "test-key-from-env"
    monkeypatch.delenv(config.KEY_ENV)
    with pytest.raises(SystemExit, match="no OpenRouter key"):
        openrouter.read_api_key()
    (tmp_path / "key").write_text("test-key-from-file\n")
    monkeypatch.setattr(config, "KEY_FILE", str(tmp_path / "key"))
    assert openrouter.read_api_key() == "test-key-from-file"
    assert "test-key" not in capsys.readouterr().out


def test_http_transport_with_a_mock_client():
    seen = {}

    def handler(request):
        body = json.loads(request.content)
        seen.update(url=str(request.url), auth=request.headers["authorization"], body=body)
        if body == {"t": "timeout"}:
            raise httpx.ReadTimeout("slow", request=request)
        if body == {"t": "html"}:
            return httpx.Response(502, text="<html>bad</html>")
        return httpx.Response(200, json={"ok": 1})

    post = openrouter.http_transport("test-key", httpx.Client(transport=httpx.MockTransport(handler)))
    assert post({"a": 1}) == openrouter.Reply(200, {"ok": 1})
    assert seen == {"url": config.API_URL, "auth": "Bearer test-key", "body": {"a": 1}}
    assert post({"t": "html"}) == openrouter.Reply(502, "<html>bad</html>")
    assert post({"t": "timeout"}) == openrouter.Reply(None, None, "ReadTimeout")
