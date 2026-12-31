"""Tests of judge.py with fake judges: every call sent once to each judge not retired, logged, resumed, or stopped."""

import json
import logging
import re

import httpx
import pytest
from eval_fakes import SENT, cap, served

import audit_dpo.config
from audit_dpo import openai_api, openrouter
from audit_dpo.eval import arena_hard, config, jobs, judge

FIVE = (("M", -0.1), ("m", -2.4), (" M", -9.0), (" m", -9.5), ("**", -12.0))
TOP = {"content": [{"token": "M", "logprob": -0.1, "top_logprobs": [{"token": t, "logprob": p} for t, p in FIVE]}]}
RUN = "qwen3-0.6b/sft/seed42"
WAITS = judge.arena_hard_waits  # the lock, which the judges fixture opens


def job(benchmark, prompt_id, turn=1, reply="r", messages=True):
    """Return one call on a reply, or AlpacaEval's tie that needs none."""
    sent = [{"role": "user", "content": f"judge {prompt_id} turn {turn}: {reply}"}] if messages else []
    return jobs.Job(
        benchmark=benchmark, prompt_id=prompt_id, turn=turn, messages=sent, unjudged=None if messages else 1.5
    )


def calls(reply="r"):
    """Return RUN's calls: two AlpacaEval items (one a tie) and one MT-Bench question's two turns."""
    return [
        job("alpaca_eval", "alpaca_0000", reply=reply),
        job("alpaca_eval", "alpaca_0001", messages=False),
        job("mt_bench", "mt_81", 1, reply=reply),
        job("mt_bench", "mt_81", 2, reply=reply),
    ]


def alpaca(body):
    """Return whether a call is AlpacaEval's, the only one that asks for logprobs."""
    return "top_logprobs" in body


def reply(body, tokens=1, logprobs=TOP, text="Fine. [[7]]", status=200):
    """Return a judge's reply: one token with logprobs for AlpacaEval, after any hidden ones, else a rated judgment."""
    one_token = alpaca(body)
    choice = {"message": {"content": "M" if one_token else text}, "finish_reason": "length" if one_token else "stop"}
    if one_token and logprobs is not None:  # as many top logprobs as the call asks for
        fill = [{"token": f"x{i}", "logprob": -20.0} for i in range(body["top_logprobs"])]
        content = [
            c | {"top_logprobs": (c["top_logprobs"] + fill)[: body["top_logprobs"]]} for c in logprobs["content"]
        ]
        choice["logprobs"] = {"content": content * tokens}
    hidden = cap(body) - 1 if one_token else 0  # GPT-6 Luna's three tokens before the one AlpacaEval reads
    usage = {"cost": 0.001, "prompt_tokens": 1000, "completion_tokens": hidden + tokens if one_token else 40}
    return httpx.Response(status, json=served(body) | {"usage": usage, "choices": [choice]})


@pytest.fixture
def routes():
    """Return the list the fake judges add each call's route to: its client's key, the URL's host and the model."""
    return []


@pytest.fixture
def judges(monkeypatch, tmp_path, routes):
    """Point the logs at a temporary folder, judge RUN's calls with fake judges, and return the posts and server."""
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    plan = {"calls": calls()}
    monkeypatch.setattr(judge, "runs", lambda: {RUN: plan["calls"]})
    monkeypatch.setattr(judge, "arena_hard_waits", lambda pulled, model: [])  # its turn has come; its tests close it
    nap = judge.time.sleep
    monkeypatch.setattr(judge.time, "sleep", lambda seconds: nap(0.002))  # retries and polling, made short
    posts, serve = [], {"answer": reply}

    def handle(request):
        body = json.loads(request.content)
        posts.append(body)
        routes.append((request.headers["authorization"], request.url.host, body["model"]))
        return serve["answer"](body)

    def fake(api, key_file_name):
        """Return a fake client of one API, which only that API's key file opens."""

        def client(key_file):
            assert key_file == getattr(audit_dpo.config, key_file_name)  # each key only from its own file
            return httpx.Client(transport=httpx.MockTransport(handle), headers={"Authorization": f"Bearer {api}"})

        return client

    monkeypatch.setattr(openrouter, "client", fake("openrouter", "OPENROUTER_KEY_FILE"))
    monkeypatch.setattr(openai_api, "client", fake("openai", "OPENAI_KEY_FILE"))
    return posts, serve, plan


def logged(judge, status=None):
    """Return the lines of RUN's log for one judge, with the given status if one is given."""
    lines = jobs.read_calls(audit_dpo.config.RUNS_DIR, RUN, judge).to_dict("records")
    return [x for x in lines if status is None or x["status"] == status]


def test_each_call_goes_once_to_each_judge_with_its_settings_and_a_rerun_sends_nothing(judges):
    posts, _, _ = judges
    judge.main()
    assert len(posts) == 3 * len(SENT)  # the tie is never sent
    assert sorted(cap(p) for p in posts) == [1, 1, 4, *[2048] * 6]  # GPT-6 Luna's AlpacaEval cap is 4
    for name in SENT:
        lines = logged(name)
        assert sorted((x["prompt_id"], x["turn"], x["status"]) for x in lines) == [
            ("alpaca_0000", 1, "ok"),
            ("mt_81", 1, "ok"),
            ("mt_81", 2, "ok"),
        ]
        assert all(list(x) == jobs.FIELDS for x in lines)
        assert next(x for x in lines if x["benchmark"] == "alpaca_eval")["logprobs"] == TOP
    judge.main()
    assert len(posts) == 3 * len(SENT)


def test_a_model_named_on_the_command_line_has_only_its_own_runs_judged_and_an_unknown_one_stops(judges, monkeypatch):
    posts, _, _ = judges
    larger = "qwen3-1.7b/sft/seed42"
    monkeypatch.setattr(judge, "runs", lambda: {RUN: calls(), larger: calls()})
    judge.main(("qwen3-1.7b",))
    assert len(posts) == 3 * len(SENT)
    for name in SENT:
        assert len(jobs.read_calls(audit_dpo.config.RUNS_DIR, larger, name)) == 3
        assert logged(name) == []  # RUN, a 0.6B run, is not sent
    with pytest.raises(SystemExit, match="qwen3-7b"):
        judge.main(("qwen3-7b",))
    assert len(posts) == 3 * len(SENT)


def test_luna_goes_through_openai_s_api_deepseek_and_hy4_through_openrouter_and_retired_gpt_4o_is_not_sent_or_reported(
    judges, routes, logs
):
    judge.main()
    luna, deepseek, hy4 = (config.JUDGES[name]["model"] for name in ("gpt-6-luna", "deepseek-v4.1-flash", "hy4-flash"))
    assert len(routes) == 9 and set(routes) == {
        ("Bearer openai", "api.openai.com", luna),
        ("Bearer openrouter", "openrouter.ai", deepseek),
        ("Bearer openrouter", "openrouter.ai", hy4),
    }
    assert SENT == judge.sent_judges() == ["deepseek-v4.1-flash", "gpt-6-luna", "hy4-flash"] and logged("gpt-4o") == []
    reported = logs()
    assert any(line.startswith("gpt-6-luna qwen3-0.6b/sft/seed42: 3 ok") for line in reported)
    assert not any("gpt-4o" in line for line in reported)


def test_every_judge_has_an_api_and_only_a_judge_is_retired():
    assert set(config.API) == set(config.JUDGES) and set(config.RETIRED) <= set(config.JUDGES)
    assert {name: config.API[name] for name in config.JUDGES} == {
        "gpt-4o": openrouter,
        "deepseek-v4.1-flash": openrouter,
        "gpt-6-luna": openai_api,
        "hy4-flash": openrouter,
    }
    for pins in config.BENCHMARK_JUDGES.values():
        assert all(isinstance(pins[name], config.API[name].Judge) for name in config.JUDGES)


@pytest.mark.parametrize(
    "name,tokens,visible,usable",
    [("gpt-6-luna", 4, 1, True), ("gpt-6-luna", 5, 1, False), ("gpt-6-luna", 4, 2, False)]
    + [
        ("deepseek-v4.1-flash", 1, 1, True),
        ("deepseek-v4.1-flash", 2, 1, False),
        ("deepseek-v4.1-flash", None, 1, True),
    ]
    + [("hy4-flash", 1, 1, True), ("hy4-flash", 2, 1, False), ("hy4-flash", 1, 2, False)]
    + [("gpt-4o", 1, 1, True), ("gpt-4o", 4, 1, False)],
)
def test_alpaca_eval_s_one_token_may_follow_luna_s_three_hidden_ones_and_no_other_judge_s(
    name, tokens, visible, usable
):
    logprobs = {"content": TOP["content"] * visible}
    attempt = openrouter.ScoredAttempt(status="ok", text="M", logprobs=logprobs, completion_tokens=tokens)
    why = judge.unusable(job("alpaca_eval", "alpaca_0000"), name, attempt)
    assert (why is None) is usable
    if not usable:
        assert why == f"AlpacaEval wants one token and its top logprobs, got {tokens} tokens"


def test_a_regenerated_reply_is_judged_again(judges):
    posts, _, plan = judges
    judge.main()
    plan["calls"] = calls(reply="a longer, regenerated reply")
    judge.main()
    assert len(posts) == 2 * 3 * len(SENT)


def test_only_the_call_that_kept_failing_is_sent_again(judges):
    posts, serve, _ = judges

    def flaky(body):
        failing = body["model"] == config.JUDGES["gpt-6-luna"]["model"] and body["messages"][0]["content"].startswith(
            "judge mt_81 turn 2"
        )
        return httpx.Response(503) if failing else reply(body)

    serve["answer"] = flaky
    judge.main()
    assert len(posts) == 3 * len(SENT) - 1 + 4  # GPT-6 Luna's call is tried 4 times, then left
    serve["answer"] = reply
    judge.main()
    assert len(posts) == 3 * len(SENT) + 4 and len(logged("gpt-6-luna", "ok")) == 3


@pytest.mark.parametrize(
    "answer,why",
    [
        (lambda body: reply(body, tokens=7), r"wants one token and its top logprobs, got (7|10) tokens"),  # 3 hidden
        (lambda body: reply(body, logprobs=None), "wants one token and its top logprobs"),
        (lambda body: reply(body | {"top_logprobs": 1}), "wants 5 top logprobs, got 1"),
        (lambda body: reply(body, text="  "), "judgment is empty"),
        (lambda body: httpx.Response(400, text="max_tokens is not supported"), "the request was refused"),
    ],
)
def test_a_reply_the_settings_did_not_hold_for_stops_the_run_and_is_sent_again_later(judges, answer, why):
    posts, serve, _ = judges
    serve["answer"] = answer
    with pytest.raises(SystemExit, match=why):
        judge.main()
    assert any(re.search(why, x["error"] or "") for judge in SENT for x in logged(judge, "error"))
    serve["answer"] = reply
    judge.main()
    assert all(len(logged(judge, "ok")) == 3 for judge in SENT)


def test_an_openrouter_content_block_is_rejected_and_not_sent_again(judges):
    posts, serve, _ = judges
    block = {"error": {"code": 403, "message": "m", "error_type": "content_policy_violation"}}
    routed = lambda body: "provider" in body  # noqa: E731
    serve["answer"] = lambda body: httpx.Response(403, json=block) if alpaca(body) and routed(body) else reply(body)
    judge.main()
    sent = len(posts)
    judge.main()
    assert len(posts) == sent and {name: len(logged(name, "rejected")) for name in SENT} == {
        "deepseek-v4.1-flash": 1,
        "gpt-6-luna": 0,
        "hy4-flash": 1,
    }


def test_ctrl_c_during_a_call_stops_every_judge(judges):
    posts, serve, plan = judges
    plan["calls"] = [job("mt_bench", f"mt_{i}", 1) for i in range(81, 161)]

    def interrupted(body):
        if len(posts) == 3:
            raise KeyboardInterrupt
        return reply(body)

    serve["answer"] = interrupted
    with pytest.raises(KeyboardInterrupt):
        judge.main()
    assert len(posts) < 3 + len(SENT) * config.WORKERS  # only calls already in flight finish


def test_the_full_run_stops_before_any_call_with_no_pulled_replies(monkeypatch, tmp_path):
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(jobs, "check_extends_pinned", lambda root: None)
    monkeypatch.setattr(jobs, "pulled_runs", lambda root: {})
    with pytest.raises(SystemExit, match="no replies pulled into runs/"):
        judge.runs()


def test_a_published_reply_changed_under_runs_stops_the_run_before_any_job_is_built(monkeypatch, tmp_path):
    monkeypatch.setattr(audit_dpo.config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path / "runs")
    for root, text in ((audit_dpo.config.REVISIONS["eval"].folder, "r"), (audit_dpo.config.RUNS_DIR, "regenerated")):
        path = root / RUN / "generations.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"responses": [text]}) + "\n", encoding="utf-8")
    monkeypatch.setattr(jobs, "pulled_runs", lambda root: pytest.fail("jobs were built before the check"))
    with pytest.raises(SystemExit, match=f"not as published .*{RUN}/generations.jsonl"):
        judge.runs()


def test_each_expected_run_not_pulled_is_warned_of_and_the_pulled_ones_are_judged(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(jobs, "check_extends_pinned", lambda root: None)
    pulled = jobs.generations_path(audit_dpo.config.RUNS_DIR, "qwen3-0.6b", "sft", 42)
    pulled.parent.mkdir(parents=True)
    pulled.touch()
    monkeypatch.setattr(jobs, "pulled_runs", lambda root: {RUN: calls()})
    assert list(judge.runs()) == [RUN]
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 2 * 9 - 1  # SFT, six methods and the two added after them, per model
    for model in audit_dpo.config.TRAINED_MODELS:
        for arm in ("audit_dpo", "confirmed_dpo", "confirmedflipped_dpo"):
            assert str(jobs.generations_path(audit_dpo.config.RUNS_DIR, model, arm, 42)) in "\n".join(warned)
    assert not any(str(pulled) in line for line in warned)


@pytest.mark.parametrize(
    "name,update,same",
    [
        ("gpt-4o", {"max_price": {"prompt": "5", "completion": "20"}}, True),
        ("gpt-4o", {"endpoint": "openai"}, True),
        ("gpt-4o", {"provider": {"sort": "price"}}, True),
        ("gpt-6-luna", {"service_tier": "default"}, True),
        (
            "gpt-6-luna",
            {"prices": openai_api.Prices(input=0.1, cached_input=0.01, cache_write=0.125, output=0.5)},
            True,
        ),
    ]
    + [(name, {"max_tokens": 2}, False) for name in ("gpt-4o", "gpt-6-luna")]
    + [(name, {"sampling": {"temperature": 0}}, False) for name in ("gpt-4o", "gpt-6-luna")]
    + [(name, {"options": {"logprobs": True, "top_logprobs": 20}}, False) for name in ("gpt-4o", "gpt-6-luna")],
)
def test_a_call_s_key_changes_with_what_reaches_the_judge_not_with_its_routing(monkeypatch, name, update, same):
    one = job("alpaca_eval", "alpaca_0000")
    before = jobs.key(one, name)
    assert jobs.key(job("alpaca_eval", "alpaca_0000", reply="another reply"), name) != before
    pin = config.ALPACA_EVAL_JUDGES[name]
    monkeypatch.setitem(config.ALPACA_EVAL_JUDGES, name, pin.model_copy(update=update))
    assert (jobs.key(one, name) == before) is same


def test_a_call_unusable_twice_is_left_out_and_the_run_goes_on(judges):
    posts, serve, _ = judges
    refuse = lambda body: httpx.Response(400, text="bad") if alpaca(body) else reply(body)  # noqa: E731
    serve["answer"] = refuse
    with pytest.raises(SystemExit, match="the request was refused"):
        judge.main()  # the first time, it may be the settings: stop
    for _ in range(2 * len(SENT)):  # a judge stopped by another before it sent the call meets it first on a rerun
        try:
            judge.main()  # the second time it is this prompt: left out as rejected, the rest go on
            break
        except SystemExit as stop:
            assert "the request was refused" in str(stop)
    for name in SENT:
        assert {x["prompt_id"] for x in logged(name, "rejected")} == {"alpaca_0000"}
        assert len(logged(name, "ok")) == 2
    sent = len(posts)
    judge.main()
    assert len(posts) == sent


@pytest.mark.parametrize(
    "answer",
    [
        lambda body: httpx.Response(400, text='{"error": {"code": "content_filter", "message": "filtered"}}'),
        lambda body: httpx.Response(
            200,
            json=served(body)
            | {"usage": {"prompt_tokens": 1000, "completion_tokens": 0}}
            | {"choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}]},
        ),
    ],
)
def test_a_content_filter_leaves_out_that_prompt_without_a_stop(judges, answer):
    _, serve, _ = judges
    serve["answer"] = lambda body: answer(body) if alpaca(body) else reply(body)
    judge.main()
    for name in SENT:
        assert [x["prompt_id"] for x in logged(name, "rejected")] == ["alpaca_0000"]


def test_new_judge_settings_are_judged_again(judges, monkeypatch):
    posts, _, _ = judges
    judge.main()
    pin = config.ALPACA_EVAL_JUDGES["gpt-6-luna"]
    monkeypatch.setitem(
        config.ALPACA_EVAL_JUDGES, "gpt-6-luna", pin.model_copy(update={"options": pin.options | {"top_logprobs": 20}})
    )
    judge.main()
    assert len(posts) == 3 * len(SENT) + 1 and posts[-1]["top_logprobs"] == 20  # only Luna's AlpacaEval call changed


def test_hidden_reasoning_tokens_stop_the_run(judges):
    _, serve, _ = judges

    def reasoned(body):
        answer = reply(body)
        if alpaca(body):
            payload = json.loads(answer.content)
            payload["usage"]["completion_tokens"] = 300  # one visible token, 299 spent reasoning
            return httpx.Response(200, json=payload)
        return answer

    serve["answer"] = reasoned
    with pytest.raises(SystemExit, match="got 300 tokens"):
        judge.main()


def test_a_retry_wait_ends_at_a_stop(monkeypatch):
    naps, stopped = [], judge.threading.Event()
    monkeypatch.setattr(openrouter.time, "sleep", naps.append)
    openrouter.pause(2, stopped)
    assert naps == [0.1] * 20
    stopped.set()
    openrouter.pause(32, stopped)
    assert len(naps) == 20


def arena_hard_calls():
    """Return two Arena-Hard questions' games."""
    return [job("arena_hard", question, game) for question in ("q1", "q2") for game in (1, 2)]


def test_an_arena_hard_judgment_with_no_label_is_continued_once_and_a_rerun_sends_nothing(judges):
    posts, serve, plan = judges
    plan["calls"] = arena_hard_calls()

    def judged(body):
        first = len(body["messages"]) == 1
        unlabelled = first and "q1 turn 1" in body["messages"][0]["content"]
        return reply(body, text="Both are fine." if unlabelled else "My final verdict is [[A>B]].")

    serve["answer"] = judged
    judge.main()
    assert len(posts) == (4 + 1) * len(SENT) and {(cap(p), p["temperature"]) for p in posts} == {(4096, 0)}
    again = [p for p in posts if len(p["messages"]) == 3]
    assert len(again) == len(SENT) and again[0]["messages"][1:] == [
        {"role": "assistant", "content": "Both are fine."},
        {"role": "user", "content": arena_hard.FOLLOW_UP},
    ]
    assert all(len(logged(name, "ok")) == 5 for name in SENT)
    judge.main()
    assert len(posts) == 5 * len(SENT)


def test_a_second_attempt_that_failed_is_sent_on_the_rerun(judges):
    posts, serve, plan = judges
    plan["calls"] = arena_hard_calls()[:1]

    def flaky(body):
        return httpx.Response(503) if len(body["messages"]) == 3 else reply(body, text="Both are fine.")

    serve["answer"] = flaky
    judge.main()
    assert len(posts) == (1 + 4) * len(SENT)  # the second attempt is tried 4 times, then left
    serve["answer"] = lambda body: reply(body, text="[[B>>A]]")
    judge.main()
    assert len(posts) == 6 * len(SENT) and all(len(logged(name, "ok")) == 2 for name in SENT)


def test_arena_hard_waits_for_its_model_s_runs_and_their_other_calls_then_goes_last(judges, monkeypatch):
    posts, serve, plan = judges
    other, elsewhere = "qwen3-0.6b/full_dpo/seed42", "qwen3-1.7b/sft/seed42"
    expected = {
        RUN: ("qwen3-0.6b", "sft", 42),
        other: ("qwen3-0.6b", "full_dpo", 42),
        elsewhere: ("qwen3-1.7b", "sft", 42),
    }
    monkeypatch.setattr(jobs, "expected_runs", lambda: expected)
    monkeypatch.setattr(jobs, "pulled_runs", lambda root: {RUN: plan["calls"]})
    monkeypatch.setattr(judge, "arena_hard_waits", WAITS)
    serve["answer"] = lambda body: reply(body, text="My final verdict is [[A>B]].")
    plan["calls"] = calls() + arena_hard_calls()
    with pytest.raises(SystemExit, match=f"judged last.*{other} has no replies.*{SENT[0]} {RUN} owes 3 calls") as stop:
        judge.main()
    assert posts == [] and elsewhere not in str(stop.value)  # nothing is sent; the other model's run is not awaited
    plan["calls"] = calls()
    judge.main()
    del expected[other]
    plan["calls"] = calls() + arena_hard_calls()
    judge.main()  # its model's runs are in and no other call is owed: Arena-Hard-Auto's turn, whatever the other model
    assert [cap(p) == 4096 for p in posts] == [False] * 3 * len(SENT) + [True] * 4 * len(SENT)


def test_arena_hard_s_own_calls_owed_do_not_hold_it_back(monkeypatch, tmp_path):
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(jobs, "expected_runs", lambda: {RUN: ("qwen3-0.6b", "sft", 42)})
    assert WAITS({RUN: arena_hard_calls()}, "qwen3-0.6b") == []
    assert WAITS({RUN: calls()}, "qwen3-0.6b") == [f"{name} {RUN} owes 3 calls" for name in SENT]
    assert WAITS({RUN: calls()}, "qwen3-1.7b") == []  # another model's calls owed do not hold it back
