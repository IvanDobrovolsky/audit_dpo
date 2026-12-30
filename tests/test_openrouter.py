"""Tests of audit_dpo/openrouter.py with a mock HTTP transport: the pinned bodies, statuses, stops, retries, the key."""

import json
import socket

import httpx
import pandas as pd
import pydantic
import pytest

from audit_dpo import openrouter
from audit_dpo.panel import config

CLAUDE = config.JUDGES["claude"]
USER = [{"role": "user", "content": "u"}]  # the one user message every panel call sends
BLOCKED = "Gemini blocked the request: PROHIBITED_CONTENT. The prompt could not be submitted."
KEY_LIMIT = {"message": "Key limit exceeded (total limit). $11.02 of $11.00 used", "code": 403}
SETTINGS = '"plugins": [{"id": "context-compression", "enabled": false}], "usage": {"include": true}'
PROVIDER = '"allow_fallbacks": false, "require_parameters": true, "data_collection": "deny", "zdr": true'
BODIES = {
    "claude": '{"model": "anthropic/claude-haiku-5.5", "messages": [{"role": "user", "content": "u"}], "max_tokens": 16, '
    f'"provider": {{"only": ["amazon-bedrock"], {PROVIDER}, "max_price": {{"prompt": "0.1", "completion": "0.5"}}}}, '
    f'{SETTINGS}, "reasoning": {{"enabled": false}}}}',
    "gemini": '{"model": "google/gemini-3.1-flash-lite", "messages": [{"role": "user", "content": "u"}], '
    '"max_tokens": 256, "temperature": 0, "top_p": 1, "seed": 20261002, '
    f'"provider": {{"only": ["google-vertex/global"], {PROVIDER}, '
    f'"max_price": {{"prompt": "0.25", "completion": "1.5"}}}}, {SETTINGS}, "reasoning": {{"effort": "minimal"}}}}',
    "llama": '{"model": "meta-llama/llama-3.3-70b-instruct", "messages": [{"role": "user", "content": "u"}], '
    '"max_tokens": 16, "temperature": 0, "top_p": 1, "top_k": 0, "frequency_penalty": 0, "presence_penalty": 0, '
    '"repetition_penalty": 1, "seed": 20261002, '
    f'"provider": {{"only": ["akashml/fp8"], {PROVIDER}, "max_price": {{"prompt": "0.2", "completion": "0.52"}}, '
    f'"quantizations": ["fp8"]}}, {SETTINGS}, "logprobs": true, "top_logprobs": 20}}',
}


def answer(text="A", model=CLAUDE.served_models[1], provider=CLAUDE.served_provider, cost=0.0001):
    """Return an HTTP 200 reply, by default from Claude's pinned model and endpoint."""
    body = {"model": model, "provider": provider, "choices": [{"message": {"content": text}}], "usage": {"cost": cost}}
    return httpx.Response(200, json=body)


def choice_error():
    """Return an HTTP 200 reply from the pinned model whose choice reports an upstream failure."""
    body = {"model": CLAUDE.served_models[1], "provider": CLAUDE.served_provider, "choices": [{"error": {"code": 502}}]}
    return httpx.Response(200, json=body)


def upstream_error(code):
    """Return an HTTP 200 whose body, after keep-alive whitespace, is an error in place of the reply."""
    body = {"id": "gen-1", "error": {"message": "Network connection lost.", "code": code}}
    return httpx.Response(200, content=b"\n   \n" + json.dumps(body).encode())


def mock(*replies):
    """Return a client that answers each post with the next reply (raising it if it is an exception), and the bodies."""
    sent, queue = [], list(replies)

    def handle(request):
        sent.append(json.loads(request.content))
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return httpx.Client(transport=httpx.MockTransport(handle)), sent


def test_no_test_can_open_a_network_connection():
    with pytest.raises(AssertionError, match="network"):
        socket.create_connection(None)
    with socket.socket() as s, pytest.raises(AssertionError, match="network"):
        s.connect(None)


@pytest.mark.parametrize("judge", list(config.JUDGES))
def test_each_body_is_exactly_the_pinned_one(judge):
    assert json.dumps(openrouter.request_body(config.JUDGES[judge], USER)) == BODIES[judge]


@pytest.mark.parametrize(
    "reply,status",
    [(answer(), "ok"), (answer("I prefer A"), "ok"), (httpx.ReadTimeout("slow"), "error")]
    + [(httpx.Response(s, text="refused"), "rejected") for s in (400, 413, 422)]
    + [(httpx.Response(403, json={"error": {"message": BLOCKED, "code": 403}}), "rejected")]
    + [
        (
            httpx.Response(
                403, json={"error": {"code": 403, "message": "m", "error_type": "content_policy_violation"}}
            ),
            "rejected",
        )
    ]
    + [(httpx.Response(403, json={"error": {"code": 403, "message": "m", "error_type": "refusal"}}), "rejected")]
    + [(httpx.Response(403, json={"error": {"message": "x", "metadata": {"flagged_input": "..."}}}), "rejected")]
    + [(httpx.Response(s, text="busy"), "error") for s in (408, 429, 500, 502, 503)]
    + [(httpx.Response(200, text="<html>bad gateway</html>"), "error"), (choice_error(), "error")]
    + [(upstream_error(502), "error"), (upstream_error(429), "error")],
)
def test_each_reply_becomes_one_line(reply, status):
    http, sent = mock(reply)
    line = openrouter.attempt(http, CLAUDE, openrouter.request_body(CLAUDE, USER))
    assert line.status == status
    assert list(openrouter.Attempt.model_fields) == ["status", "text", "model", "cost_usd", "error", "t_utc"]
    assert list(line.model_dump())[6:] == ["finish_reason", "logprobs", "prompt_tokens", "completion_tokens"]
    assert sent == [openrouter.request_body(CLAUDE, USER)]
    if status == "ok":
        assert line.model == CLAUDE.served_models[1] and line.cost_usd == 0.0001 and line.error is None
    else:
        assert line.text is None and line.cost_usd == 0 and line.error


def test_an_ok_reply_keeps_its_logprobs_and_token_counts():
    logprobs = {"content": [{"token": "M", "logprob": -0.1, "top_logprobs": [{"token": "M", "logprob": -0.1}]}]}
    body = {"model": CLAUDE.served_models[1], "provider": CLAUDE.served_provider}
    body |= {"choices": [{"message": {"content": "M"}, "logprobs": logprobs, "finish_reason": "length"}]}
    body |= {"usage": {"cost": 0.002, "prompt_tokens": 1503, "completion_tokens": 1}}
    http, _ = mock(httpx.Response(200, json=body))
    line = openrouter.attempt(http, CLAUDE, openrouter.request_body(CLAUDE, USER))
    assert (line.text, line.logprobs, line.prompt_tokens, line.completion_tokens) == ("M", logprobs, 1503, 1)
    assert line.finish_reason == "length"


def test_the_messages_are_sent_as_given():
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    assert openrouter.request_body(CLAUDE, messages)["messages"] == messages


def malformed(**fields):
    """Return an HTTP 200 reply from Claude's pinned model and endpoint with some fields of the wrong type."""
    body = {"model": CLAUDE.served_models[1], "provider": CLAUDE.served_provider, "choices": []}
    return httpx.Response(200, json=body | fields)


@pytest.mark.parametrize(
    "reply",
    [answer(provider="Anthropic"), answer(model="anthropic/claude-other"), httpx.Response(200, json={"error": 1})]
    + [httpx.Response(s, text="no credit") for s in (401, 402, 403, 404)]
    + [malformed(choices={}), malformed(usage=None), malformed(model=5), malformed(choices=[{"finish_reason": 1}])]
    + [upstream_error(402), upstream_error(None), httpx.Response(403, json={"error": KEY_LIMIT})],
)
def test_a_bad_key_no_credit_a_malformed_reply_or_an_unpinned_model_stops_the_run(reply):
    http, _ = mock(reply)
    with pytest.raises(SystemExit, match="stopped: anthropic/claude-haiku-5.5 replied HTTP"):
        openrouter.attempt(http, CLAUDE, openrouter.request_body(CLAUDE, USER))


@pytest.mark.parametrize(
    "change",
    [{"samplng": {}}, {"served_models": "anthropic/claude-haiku-5"}, {"max_price": {"prompt": 0.1}}]
    + [{"sampling": {"temperature": "0"}}, {"max_tokens": "16"}],
)
def test_a_judge_with_a_misspelled_or_mistyped_setting_is_refused(change):
    with pytest.raises(pydantic.ValidationError):
        openrouter.Judge(**CLAUDE.model_dump() | change)


def test_the_account_user_id_never_reaches_the_log():
    body = (
        '{"error":{"message":"Provider returned error","code":502},"user_id":"user_3CkNLpf","openrouter_metadata":{}}'
    )
    http, _ = mock(httpx.Response(502, text=body))
    line = openrouter.attempt(http, CLAUDE, openrouter.request_body(CLAUDE, USER))
    assert "user_3CkNLpf" not in line.error and '"user_id":"[removed]"' in line.error
    assert openrouter.clip('x "user_id":"user_abc') == 'x "user_id":"[removed]"'  # cut inside the id


def test_an_error_is_retried_after_2_8_and_32_seconds_then_left(monkeypatch):
    waits = []
    monkeypatch.setattr(openrouter.time, "sleep", waits.append)
    http, sent = mock(httpx.Response(429), httpx.ReadTimeout("slow"), answer("B"))
    assert [x.status for x in openrouter.attempts(http, CLAUDE, USER)] == ["error", "error", "ok"]
    assert waits == [0, 2, 8] and len(sent) == 3
    http, sent = mock(*[httpx.Response(503)] * 5)
    assert [x.status for x in openrouter.attempts(http, CLAUDE, USER)] == ["error"] * 4 and len(sent) == 4
    http, sent = mock(httpx.Response(400))
    assert [x.status for x in openrouter.attempts(http, CLAUDE, USER)] == ["rejected"] and len(sent) == 1


def test_the_client_reads_the_key_only_from_the_secrets_file(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-from-env")
    (tmp_path / "key").write_text("test-key-from-file\n")
    assert openrouter.client(str(tmp_path / "key")).headers["authorization"] == "Bearer test-key-from-file"


@pytest.mark.parametrize("content", [None, "", " \n"])
def test_a_missing_or_empty_key_file_stops_before_any_call(monkeypatch, tmp_path, content):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-from-env")
    if content is not None:
        (tmp_path / "key").write_text(content)
    with pytest.raises(SystemExit, match="put the OpenRouter key in") as stop:
        openrouter.client(str(tmp_path / "key"))
    assert "test-key" not in str(stop.value)


def test_a_torn_line_is_skipped_even_when_it_ends_in_a_brace_and_the_next_line_starts_clean(tmp_path):
    path = tmp_path / "log.jsonl"
    whole = {"job": "a", "status": "ok", "logprobs": {"content": [{"token": "m"}]}}
    openrouter.append(path, whole)
    torn = json.dumps({"job": "b", "status": "ok", "logprobs": {"content": [{"token": "M"}]}})[:-3]
    assert torn.endswith("}")
    path.write_text(path.read_text(encoding="utf-8") + torn, encoding="utf-8")
    openrouter.end_torn_line(path)
    openrouter.append(path, {"job": "c", "status": "error"})
    assert [line["job"] for line in openrouter.read_lines(path)] == ["a", "c"]
    assert openrouter.read_lines(tmp_path / "missing.jsonl") == []


def test_a_line_holding_a_line_separator_is_read_whole_not_taken_for_a_torn_one(tmp_path):
    path = tmp_path / "log.jsonl"
    line = {"job": "a", "status": "ok", "text": "one\u2028two\u2029three\x85four"}
    path.write_text(json.dumps(line, ensure_ascii=False) + "\n", encoding="utf-8")
    assert openrouter.read_lines(path) == [line]


def test_a_job_is_done_when_its_last_line_is_ok_or_rejected():
    lines = pd.DataFrame(
        {
            "job": ["a", "a", "b", "c", "c"],
            "turn": [1, 1, 1, 1, 1],
            "status": ["error", "ok", "rejected", "ok", "error"],
        }
    )
    assert openrouter.done(lines, ["job", "turn"]) == {("a", 1), ("b", 1)}
