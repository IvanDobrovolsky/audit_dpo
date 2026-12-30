"""Tests of audit_dpo/openai_api.py with a mock HTTP transport: the pinned bodies, statuses, stops, cost, ids and the key."""

import json

import httpx
import pydantic
import pytest

from audit_dpo import openai_api, openrouter
from audit_dpo.eval import config

LUNA = config.MT_BENCH_JUDGES["gpt-6-luna"]
USER = [{"role": "user", "content": "u"}]
SETTINGS = '"service_tier": "flex", "reasoning_effort": "none", "store": false'
BODIES = {
    "alpaca_eval": '{"model": "gpt-6-luna", "messages": [{"role": "user", "content": "u"}], '
    f'"max_completion_tokens": 4, "temperature": 1, "top_p": 1, {SETTINGS}, "logprobs": true, "top_logprobs": 5}}',
    "mt_bench": '{"model": "gpt-6-luna", "messages": [{"role": "user", "content": "u"}], '
    f'"max_completion_tokens": 2048, "temperature": 0, {SETTINGS}}}',
    "arena_hard": '{"model": "gpt-6-luna", "messages": [{"role": "user", "content": "u"}], '
    f'"max_completion_tokens": 4096, "temperature": 0, {SETTINGS}}}',
}
USAGE = {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 200}, "completion_tokens": 4}
RATE_LIMIT = {
    "error": {"message": "Rate limit reached", "type": "requests", "param": None, "code": "rate_limit_exceeded"}
}
NO_CREDIT = {
    "error": {
        "message": "You exceeded your quota",
        "type": "insufficient_quota",
        "param": None,
        "code": "insufficient_quota",
    }
}


def answer(text="Fine. [[7]]", model="gpt-6-luna", tier="flex", usage=USAGE):
    """Return an HTTP 200 reply, by default from GPT-6 Luna on Flex."""
    choice = {"message": {"content": text, "refusal": None}, "finish_reason": "stop", "logprobs": None}
    return httpx.Response(200, json={"model": model, "service_tier": tier, "choices": [choice], "usage": usage})


def mock(*replies):
    """Return a client that answers each post with the next reply (raising it if it is an exception), and the posts."""
    sent, queue = [], list(replies)

    def handle(request):
        sent.append((str(request.url), json.loads(request.content)))
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return httpx.Client(transport=httpx.MockTransport(handle)), sent


def sent_once(reply, judge=LUNA):
    """Return the attempt one call gets from a reply, and check the call went once to OpenAI's URL with its body."""
    http, sent = mock(reply)
    body = openai_api.request_body(judge, USER)
    line = openai_api.attempt(http, judge, body)
    assert sent == [(openai_api.URL, body)]
    return line


@pytest.mark.parametrize("benchmark", list(BODIES))
def test_each_body_is_exactly_the_pinned_one_with_no_openrouter_field(benchmark):
    pin = config.BENCHMARK_JUDGES[benchmark]["gpt-6-luna"]
    assert json.dumps(openai_api.request_body(pin, USER)) == BODIES[benchmark]


@pytest.mark.parametrize(
    "reply,status",
    [(answer(), "ok"), (answer("I prefer A", usage=USAGE | {"prompt_tokens_details": {}}), "ok")]
    + [(httpx.ReadTimeout("slow"), "error"), (httpx.ConnectError("lost"), "error")]
    + [(httpx.Response(s, json={"error": {"code": "invalid_request_error"}}), "rejected") for s in (400, 413, 422)]
    + [(httpx.Response(s, json=RATE_LIMIT), "error") for s in (408, 429, 500, 502, 503)]
    + [(httpx.Response(200, text="<html>bad gateway</html>"), "error")],
)
def test_each_reply_becomes_one_line(reply, status):
    line = sent_once(reply)
    assert line.status == status and isinstance(line, openrouter.ScoredAttempt)
    if status == "ok":
        assert (line.model, line.finish_reason, line.error) == ("gpt-6-luna", "stop", None)
        assert (line.prompt_tokens, line.completion_tokens) == (1000, 4)
    else:
        assert line.text is None and line.cost_usd == 0 and line.error


@pytest.mark.parametrize(
    "reply",
    [answer(model="gpt-6-luna-mini"), answer(model="gpt-4o-2024-08-06"), answer(tier="default"), answer(tier=None)]
    + [httpx.Response(s, json={"error": {"code": "invalid_api_key"}}) for s in (401, 403, 404)]
    + [httpx.Response(429, json=NO_CREDIT), httpx.Response(503, json=NO_CREDIT)]
    + [answer(usage=None), answer(usage={"prompt_tokens": 5}), answer(usage=USAGE | {"completion_tokens": "four"})]
    + [httpx.Response(200, json={"model": "gpt-6-luna", "service_tier": "flex", "choices": {}, "usage": USAGE})]
    + [httpx.Response(200, json=[])],
)
def test_a_bad_key_no_credit_a_malformed_reply_or_another_model_or_tier_stops_the_run(reply):
    with pytest.raises(SystemExit, match="stopped: gpt-6-luna replied HTTP"):
        sent_once(reply)


def test_an_error_is_retried_after_2_8_and_32_seconds_then_left_and_no_credit_is_never_retried(monkeypatch):
    waits = []
    monkeypatch.setattr(openrouter.time, "sleep", waits.append)
    http, sent = mock(httpx.Response(429, json=RATE_LIMIT), httpx.ReadTimeout("slow"), answer("B"))
    assert [x.status for x in openai_api.attempts(http, LUNA, USER)] == ["error", "error", "ok"]
    assert waits == [0, 2, 8] and len(sent) == 3
    http, sent = mock(*[httpx.Response(503)] * 5)
    assert [x.status for x in openai_api.attempts(http, LUNA, USER)] == ["error"] * 4 and len(sent) == 4
    http, sent = mock(httpx.Response(429, json=NO_CREDIT), answer())
    with pytest.raises(SystemExit, match="insufficient_quota"):
        list(openai_api.attempts(http, LUNA, USER))
    assert len(sent) == 1


@pytest.mark.parametrize("code", ["flex_unavailable", "rate_limit_exceeded", None])
def test_flex_without_capacity_a_rate_limit_or_a_bare_429_is_tried_again(code):
    assert sent_once(httpx.Response(429, json={"error": {"message": "busy", "code": code}})).status == "error"


def test_any_other_429_code_needs_a_billing_change_so_it_stops_the_run():
    with pytest.raises(SystemExit, match="billing_hard_limit_reached"):
        sent_once(httpx.Response(429, json={"error": {"message": "limit", "code": "billing_hard_limit_reached"}}))


def test_openai_s_usage_policy_block_is_a_content_filter_and_another_400_a_refusal():
    flagged = {
        "error": {"message": "Invalid prompt: flagged", "type": "invalid_request_error", "code": "invalid_prompt"}
    }
    line = sent_once(httpx.Response(400, json=flagged))
    assert line.status == "rejected" and line.error.startswith("content_filter, HTTP 400")
    line = sent_once(httpx.Response(400, json={"error": {"message": "max_tokens reached", "code": None}}))
    assert line.status == "rejected" and line.error.startswith("HTTP 400")


def test_a_reply_with_reasoning_tokens_stops_a_judge_pinned_with_reasoning_effort_none():
    usage = USAGE | {"completion_tokens_details": {"reasoning_tokens": 0}}
    assert sent_once(answer(usage=usage)).status == "ok"
    with pytest.raises(SystemExit, match="reasoned although its reasoning_effort is none"):
        sent_once(answer(usage=USAGE | {"completion_tokens_details": {"reasoning_tokens": 12}}))


def test_the_cost_comes_from_the_tokens_and_the_flex_prices_cached_input_at_its_own_rate():
    assert LUNA.prices == openai_api.Prices(input=0.05, cached_input=0.005, cache_write=0.0625, output=0.25)
    assert sent_once(answer()).cost_usd == pytest.approx((800 * 0.05 + 200 * 0.005 + 4 * 0.25) / 1e6)
    uncached = openai_api.Usage(prompt_tokens=1000, completion_tokens=4)
    assert openai_api.cost(LUNA, uncached) == pytest.approx((1000 * 0.05 + 4 * 0.25) / 1e6)
    written = openai_api.Usage.model_validate(
        {
            "prompt_tokens": 1000,
            "prompt_tokens_details": {"cached_tokens": 200, "cache_write_tokens": 700},
            "completion_tokens": 4,
        }
    )
    assert openai_api.cost(LUNA, written) == pytest.approx((100 * 0.05 + 200 * 0.005 + 700 * 0.0625 + 4 * 0.25) / 1e6)


def test_an_alpaca_eval_reply_keeps_its_one_visible_token_s_logprobs_after_three_hidden_ones():
    logprobs = {"content": [{"token": "m", "logprob": -0.1, "top_logprobs": [{"token": "m", "logprob": -0.1}]}]}
    choice = {"message": {"content": "m"}, "logprobs": logprobs | {"refusal": None}, "finish_reason": "length"}
    reply = httpx.Response(
        200, json={"model": "gpt-6-luna", "service_tier": "flex", "choices": [choice], "usage": USAGE}
    )
    line = sent_once(reply, config.ALPACA_EVAL_JUDGES["gpt-6-luna"])
    assert (line.text, line.logprobs["content"], line.completion_tokens) == ("m", logprobs["content"], 4)


def test_the_organization_and_project_ids_never_reach_the_log_or_the_stop():
    ids = "Rate limit reached for gpt-6-luna in organization org-AbC123xyz in project proj_XyZ789abc"
    line = sent_once(httpx.Response(429, json={"error": {"message": ids, "code": "rate_limit_exceeded"}}))
    assert "AbC123xyz" not in line.error and "XyZ789abc" not in line.error
    assert "organization org-[removed] in project proj_[removed]" in line.error
    with pytest.raises(SystemExit) as stop:
        sent_once(httpx.Response(401, json={"error": {"message": "Incorrect API key for org-AbC123xyz"}}))
    assert "AbC123xyz" not in str(stop.value) and "org-[removed]" in str(stop.value)
    assert openai_api.clip("x org-abcdef", 6) == "x org-"  # removed before the cut, so no part of an id is kept
    wrong = "Incorrect API key provided: sk-proj-********************wxyz. You can find your API key at ..."
    with pytest.raises(SystemExit) as stop:
        sent_once(httpx.Response(401, json={"error": {"message": wrong, "code": "invalid_api_key"}}))
    assert "wxyz" not in str(stop.value) and "sk-[removed]" in str(stop.value)
    assert openai_api.clip("for user-AbC123xyz") == "for user-[removed]"


@pytest.mark.parametrize(
    "change",
    [{"servce_tier": "flex"}, {"endpoint": "azure"}, {"prices": {"input": 0.05, "output": 0.25}}]
    + [{"prices": {"input": "0.05", "cached_input": 0.005, "cache_write": 0.0625, "output": 0.25}}]
    + [{"max_tokens": "4"}],
)
def test_a_judge_with_a_misspelled_missing_or_mistyped_setting_is_refused(change):
    with pytest.raises(pydantic.ValidationError):
        openai_api.Judge(**LUNA.model_dump() | change)


def test_the_client_reads_the_key_only_from_its_file_and_waits_900_s_for_flex(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-from-env")
    (tmp_path / "key").write_text("test-key-from-file\n")
    http = openai_api.client(str(tmp_path / "key"))
    assert http.headers["authorization"] == "Bearer test-key-from-file" and http.timeout.read == 900


@pytest.mark.parametrize("content", [None, "", " \n"])
def test_a_missing_or_empty_key_file_stops_before_any_call(monkeypatch, tmp_path, content):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-from-env")
    if content is not None:
        (tmp_path / "key").write_text(content)
    with pytest.raises(SystemExit, match="put the OpenAI key in") as stop:
        openai_api.client(str(tmp_path / "key"))
    assert "test-key" not in str(stop.value)
