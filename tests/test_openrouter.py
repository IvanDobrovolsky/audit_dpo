"""Tests of openrouter.py with fake transports; no network connection is opened."""

import json
import socket

import httpx
import pytest

import config
import openrouter as orr
from audit_dpo.hashspec import canonical_bytes

CLAUDE, GEMINI, LLAMA = config.JUDGES["claude"], config.JUDGES["gemini"], config.JUDGES["llama33"]
CODED_FIELDS = {"served_model", "served_provider", "usage", "text", "verdict", "code", "error"}


def answer(judge, text="A", model=None, provider=None, cost=0.0001):
    """Return an HTTP 200 reply from the pinned endpoint."""
    body = {
        "id": "gen-1",
        "model": judge.returned_models[0] if model is None else model,
        "provider": judge.returned_provider if provider is None else provider,
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 1, "cost": cost},
    }
    return orr.Reply(200, {"content-type": "application/json"}, body)


def test_no_test_can_open_a_network_connection():
    with pytest.raises(AssertionError, match="network"):
        socket.create_connection(None)  # the real function would fail on None before connecting
    with socket.socket() as s, pytest.raises(AssertionError, match="network"):
        s.connect(None)


def test_request_bodies_follow_the_pins():
    claude = orr.request_body(CLAUDE, "u")
    assert claude["messages"] == [{"role": "user", "content": "u"}]
    assert "temperature" not in claude and "seed" not in claude and claude["reasoning"] == {"enabled": False}
    p = claude["provider"]
    assert p["only"] == ["amazon-bedrock"] and p["allow_fallbacks"] is False and p["require_parameters"] is True
    assert p["zdr"] is True and p["data_collection"] == "deny" and p["max_price"] == {"prompt": 0.1, "completion": 0.5}
    assert claude["usage"] == {"include": True} and claude["max_tokens"] == 16
    gemini = orr.request_body(GEMINI, "u")
    assert gemini["temperature"] == 0 and gemini["seed"] == 20261002 and gemini["reasoning"] == {"effort": "minimal"}
    assert gemini["max_tokens"] == 256
    llama = orr.request_body(LLAMA, "u")
    assert llama["logprobs"] is True and llama["top_logprobs"] == 20 and llama["provider"]["quantizations"] == ["fp8"]
    assert llama["top_k"] == 0 and llama["repetition_penalty"] == 1 and "reasoning" not in llama
    sent = json.loads(canonical_bytes(llama))
    assert sent["provider"]["max_price"] == {"prompt": "0.2", "completion": "0.52"}  # as in the 2026-11-10 calls
    assert orr.body_sha256(llama) == orr.body_sha256(orr.request_body(LLAMA, "u"))


@pytest.mark.parametrize("name", list(config.JUDGES))
def test_sampling_and_reasoning_hold_no_float(name):
    judge = config.JUDGES[name]
    settings = {**judge.sampling, **(judge.reasoning or {})}
    floats = {k: v for k, v in settings.items() if isinstance(v, float)}
    assert not floats, f"{name}: canonical_bytes would send {floats} as strings; write integers"
    sent = json.loads(canonical_bytes(orr.request_body(judge, "u")))
    assert {k: sent[k] for k in judge.sampling} == judge.sampling and sent.get("reasoning") == judge.reasoning
    assert json.loads(canonical_bytes({"temperature": 0.5})) == {"temperature": "0.5"}  # why a float is refused


@pytest.mark.parametrize(
    "text,letter",
    [("A", "A"), ("B", "B"), (" A. ", "A"), ("B.\n", "B"), ("a", None), ("A or B", None), ("**A**", None)]
    + [("Answer: A", None), ("A)", None), ("", None), (None, None), (["A"], None), ("AB", None), ("A..", None)],
)
def test_verdict_rule_is_strict(text, letter):
    assert orr.verdict_from_text(text) == letter


def no_choices(model, provider="Amazon Bedrock"):
    return orr.Reply(200, {}, {"model": model, "provider": provider, "choices": []})


@pytest.mark.parametrize(
    "reply,code",
    [
        (answer(CLAUDE), orr.VALID),
        (answer(CLAUDE, text="I prefer A"), orr.INVALID),
        (answer(CLAUDE, text=None), orr.INVALID),
        (answer(CLAUDE, text=["A"]), orr.INVALID),
        (answer(CLAUDE, provider="Anthropic"), orr.HALT),
        (answer(CLAUDE, model="anthropic/claude-other"), orr.HALT),
        (no_choices(CLAUDE.returned_models[1]), orr.API_ERROR),
        (no_choices("anthropic/claude-other"), orr.HALT),  # the pin is checked before the choices
        (no_choices(CLAUDE.returned_models[0], provider="Other"), orr.HALT),
        (orr.Reply(200, {}, {"error": {"code": 502}}), orr.HALT),
        (orr.Reply(200, {}, "<html>bad gateway</html>"), orr.HALT),
        (orr.Reply(None, {}, None, "ReadTimeout"), orr.API_ERROR),
    ]
    + [(orr.Reply(s, {}, {"error": "x"}), orr.REJECTED) for s in (400, 413, 422)]
    + [(orr.Reply(s, {}, {"error": "x"}), orr.HALT) for s in (401, 402, 403, 404, 302, 409)]
    + [(orr.Reply(s, {}, {"error": "x"}), orr.API_ERROR) for s in (408, 429, 500, 502, 503, 599)],
)
def test_reply_codes(reply, code):
    out = orr.code_reply(CLAUDE, reply)
    assert out["code"] == code and set(out) == CODED_FIELDS
    assert (out["verdict"] is not None) == (code == orr.VALID)
    assert (out["error"] is None) == (code in (orr.VALID, orr.INVALID))
    if code in (orr.VALID, orr.INVALID):
        assert out["verdict"] == orr.verdict_from_text(out["text"])


def test_codes_say_which_requests_are_done():
    assert set(orr.DONE) == {orr.VALID, orr.INVALID, orr.REJECTED}
    assert set(orr.CODES) == orr.DONE | {orr.HALT, orr.API_ERROR}


def test_costs_follow_the_reported_usage():
    reserved = orr.reservation_usd(CLAUDE, 1000)
    assert reserved == pytest.approx(((1000 + 256) * 0.10 + 16 * 0.50) / 1e6 * 1.055)
    assert orr.attempt_cost_usd(CLAUDE, answer(CLAUDE, cost=0.002), reserved) == pytest.approx(0.002 * 1.055)
    no_cost = answer(CLAUDE, cost=float("nan"))
    assert orr.attempt_cost_usd(CLAUDE, no_cost, reserved) == pytest.approx(orr.price_usd(CLAUDE, 100, 1))
    assert orr.attempt_cost_usd(CLAUDE, orr.Reply(None, {}, None, "ReadTimeout"), reserved) == reserved
    assert orr.attempt_cost_usd(CLAUDE, orr.Reply(200, {}, "not json"), reserved) == reserved
    assert orr.attempt_cost_usd(CLAUDE, orr.Reply(500, {}, {"error": "x"}), reserved) == 0
    assert orr.attempt_cost_usd(CLAUDE, orr.Reply(400, {}, {"error": "x"}), reserved) == 0
    assert orr.reported_cost_usd({"cost": 0.25}) == 0.25 and orr.reported_cost_usd(None) == 0
    assert orr.reported_cost_usd({"cost": True}) == 0 and orr.nonnegative_number(-1) is None


def test_logs_refuse_keys_and_keep_odd_values(tmp_path):
    log = orr.JsonlLog(tmp_path / "raw.jsonl", secrets=["sk-secret-value"])
    with pytest.raises(RuntimeError):
        log.append({"x": "Bearer sk-secret-value"})
    with pytest.raises(RuntimeError):
        log.append({"x": "sk-or-v1-abcdefghijk"})
    assert not (tmp_path / "raw.jsonl").exists()
    log.append({"text": "A\ud83d", "cost": float("nan")})
    assert list(orr.read_jsonl(log.path)) == [{"text": "A\ud83d", "cost": "NaN"}]


def test_read_key_from_env_or_file_and_refuse_without(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(config, "KEY_FILE", str(tmp_path / "missing"))
    monkeypatch.setenv(config.KEY_ENV, " test-key-from-env\n")
    assert orr.read_key() == "test-key-from-env"
    monkeypatch.delenv(config.KEY_ENV)
    with pytest.raises(SystemExit, match="no OpenRouter key"):
        orr.read_key()
    (tmp_path / "key").write_text("test-key-from-file\n")
    monkeypatch.setattr(config, "KEY_FILE", str(tmp_path / "key"))
    assert orr.read_key() == "test-key-from-file"
    assert "test-key" not in capsys.readouterr().out


def test_http_transport_with_a_mock_client():
    seen = {}

    def handler(request):
        seen.update(url=str(request.url), auth=request.headers["authorization"], body=request.content)
        if request.content == b"timeout":
            raise httpx.ReadTimeout("slow", request=request)
        if request.content == b"html":
            return httpx.Response(502, text="<html>bad</html>")
        return httpx.Response(200, json={"ok": 1}, headers={"x-generation-id": "g", "set-cookie": "s"})

    post = orr.http_transport("test-key", httpx.Client(transport=httpx.MockTransport(handler)))
    reply = post(b'{"a":1}')
    assert reply == orr.Reply(200, {"content-type": "application/json", "x-generation-id": "g"}, {"ok": 1})
    assert seen == {"url": config.API_URL, "auth": "Bearer test-key", "body": b'{"a":1}'}
    assert post(b"html") == orr.Reply(502, {"content-type": "text/plain; charset=utf-8"}, "<html>bad</html>")
    assert post(b"timeout") == orr.Reply(None, {}, None, "ReadTimeout")
