"""Tests of judge.py with fake judges: every call sent once to each judge, logged, resumed, or stopped."""

import json
import logging
import runpy
import sys

import httpx
import pytest

import audit_dpo.config
from audit_dpo import openrouter
from audit_dpo.eval import arena_hard, config, jobs, judge

TOP = {"content": [{"token": "M", "logprob": -0.1, "top_logprobs": [{"token": "M", "logprob": -0.1}]}]}
RUN = "qwen3-0.6b/sft/seed42"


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


def reply(body, tokens=1, logprobs=TOP, text="Fine. [[7]]", status=200):
    """Return a judge's reply: one token with logprobs for AlpacaEval, a rated judgment for MT-Bench."""
    pin = next(j for j in config.JUDGES.values() if j["model"] == body["model"])
    one_token = body["max_tokens"] == 1
    choice = {"message": {"content": "M" if one_token else text}, "finish_reason": "length" if one_token else "stop"}
    if one_token and logprobs is not None:
        choice["logprobs"] = {"content": logprobs["content"] * tokens}
    usage = {"cost": 0.001, "prompt_tokens": 1000, "completion_tokens": tokens if one_token else 40}
    payload = {"model": pin["served_models"][0], "provider": pin["served_provider"], "usage": usage}
    return httpx.Response(status, json=payload | {"choices": [choice]})


@pytest.fixture
def judges(monkeypatch, tmp_path):
    """Point the logs at a temporary folder, judge RUN's calls with fake judges, and return the posts and server."""
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    plan = {"calls": calls()}
    monkeypatch.setattr(judge, "runs", lambda name: {RUN: plan["calls"]})
    nap = judge.time.sleep
    monkeypatch.setattr(judge.time, "sleep", lambda seconds: nap(0.002))  # retries and polling, made short
    posts, serve = [], {"answer": reply}

    def handle(request):
        body = json.loads(request.content)
        posts.append(body)
        return serve["answer"](body)

    def client(key_file):
        assert key_file == audit_dpo.config.OPENROUTER_KEY_FILE  # the eval reads its key only from the key file
        return httpx.Client(transport=httpx.MockTransport(handle))

    monkeypatch.setattr(openrouter, "client", client)
    return posts, serve, plan


def logged(judge, status=None):
    """Return the lines of RUN's log for one judge, with the given status if one is given."""
    lines = jobs.read_calls(audit_dpo.config.RUNS_DIR, RUN, judge).to_dict("records")
    return [x for x in lines if status is None or x["status"] == status]


def test_each_call_goes_once_to_each_judge_with_its_settings_and_a_rerun_sends_nothing(judges):
    posts, _, _ = judges
    judge.main("all")
    assert len(posts) == 3 * 2  # the tie is never sent
    assert sorted(p["max_tokens"] for p in posts) == [1, 1, 2048, 2048, 2048, 2048]
    for name in config.JUDGES:
        lines = logged(name)
        assert sorted((x["prompt_id"], x["turn"], x["status"]) for x in lines) == [
            ("alpaca_0000", 1, "ok"),
            ("mt_81", 1, "ok"),
            ("mt_81", 2, "ok"),
        ]
        assert all(list(x) == jobs.FIELDS for x in lines)
        assert next(x for x in lines if x["benchmark"] == "alpaca_eval")["logprobs"] == TOP
    judge.main("all")
    assert len(posts) == 6


def test_a_regenerated_reply_is_judged_again(judges):
    posts, _, plan = judges
    judge.main("all")
    plan["calls"] = calls(reply="a longer, regenerated reply")
    judge.main("all")
    assert len(posts) == 12


def test_only_the_call_that_kept_failing_is_sent_again(judges):
    posts, serve, _ = judges

    def flaky(body):
        failing = body["model"] == config.JUDGES["gpt-4o"]["model"] and body["messages"][0]["content"].startswith(
            "judge mt_81 turn 2"
        )
        return httpx.Response(503) if failing else reply(body)

    serve["answer"] = flaky
    judge.main("all")
    assert len(posts) == 5 + 4  # gpt-4o's call is tried 4 times, then left
    serve["answer"] = reply
    judge.main("all")
    assert len(posts) == 10 and len(logged("gpt-4o", "ok")) == 3


@pytest.mark.parametrize(
    "answer,why",
    [
        (lambda body: reply(body, tokens=7), "wants one token and its top logprobs, got 7 tokens"),
        (lambda body: reply(body, logprobs=None), "wants one token and its top logprobs"),
        (lambda body: reply(body, text="  "), "judgment is empty"),
        (lambda body: httpx.Response(400, text="max_tokens is not supported"), "the request was refused"),
    ],
)
def test_a_reply_the_settings_did_not_hold_for_stops_the_run_and_is_sent_again_later(judges, answer, why):
    posts, serve, _ = judges
    serve["answer"] = answer
    with pytest.raises(SystemExit, match=why):
        judge.main("all")
    assert any(why in (x["error"] or "") for judge in config.JUDGES for x in logged(judge, "error"))
    serve["answer"] = reply
    judge.main("all")
    assert all(len(logged(judge, "ok")) == 3 for judge in config.JUDGES)


def test_a_content_block_is_rejected_and_not_sent_again(judges):
    posts, serve, _ = judges
    block = {"error": {"code": 403, "message": "m", "error_type": "content_policy_violation"}}
    serve["answer"] = lambda body: httpx.Response(403, json=block) if body["max_tokens"] == 1 else reply(body)
    judge.main("all")
    sent = len(posts)
    judge.main("all")
    assert len(posts) == sent and all(len(logged(judge, "rejected")) == 1 for judge in config.JUDGES)


def test_ctrl_c_during_a_call_stops_both_judges(judges):
    posts, serve, plan = judges
    plan["calls"] = [job("mt_bench", f"mt_{i}", 1) for i in range(81, 161)]

    def interrupted(body):
        if len(posts) == 3:
            raise KeyboardInterrupt
        return reply(body)

    serve["answer"] = interrupted
    with pytest.raises(KeyboardInterrupt):
        judge.main("all")
    assert len(posts) < 3 + 2 * config.WORKERS  # only calls already in flight finish


def test_a_smoke_run_fails_unless_every_call_came_back_with_a_score(judges):
    _, serve, _ = judges
    block = {"error": {"code": 403, "message": "m", "error_type": "refusal"}}
    serve["answer"] = lambda body: httpx.Response(403, json=block) if body["max_tokens"] == 1 else reply(body)
    with pytest.raises(SystemExit, match="not every call came back with a score"):
        judge.main("smoke")


def test_the_full_run_stops_before_any_call_with_no_pulled_replies(monkeypatch, tmp_path):
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(jobs, "pulled_runs", lambda root: {})
    with pytest.raises(SystemExit, match="no replies pulled into runs/"):
        judge.runs("all")


@pytest.mark.parametrize("args", [[], ["everything"], ["smoke", "all"]])
def test_the_command_line_must_name_smoke_or_all(args):
    with pytest.raises(SystemExit, match=r"^usage: .* smoke\|all"):
        judge.configuration(args)
    assert [judge.configuration([name]) for name in ("smoke", "all")] == ["smoke", "all"]


def test_each_expected_run_not_pulled_is_warned_of_and_the_pulled_ones_are_judged(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    pulled = jobs.generations_path(audit_dpo.config.RUNS_DIR, "qwen3-0.6b", "sft", 42)
    pulled.parent.mkdir(parents=True)
    pulled.touch()
    monkeypatch.setattr(jobs, "pulled_runs", lambda root: {RUN: calls()})
    assert list(judge.runs("all")) == [RUN]
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert (
        len(warned)
        == len(audit_dpo.config.TRAINED_MODELS) * len(audit_dpo.config.ARMS) * len(audit_dpo.config.SEEDS) - 1
    )
    assert str(jobs.generations_path(audit_dpo.config.RUNS_DIR, "qwen3-1.7b", "audit_dpo", 42)) in "\n".join(warned)
    assert not any(str(pulled) in line for line in warned)


@pytest.mark.parametrize(
    "update,same",
    [
        ({"max_price": {"prompt": "5", "completion": "20"}}, True),
        ({"endpoint": "openai"}, True),
        ({"provider": {"sort": "price"}}, True),
        ({"max_tokens": 2}, False),
        ({"sampling": {"temperature": 0}}, False),
        ({"options": {"logprobs": True, "top_logprobs": 20}}, False),
    ],
)
def test_a_call_s_key_changes_with_what_reaches_the_judge_not_with_its_routing(monkeypatch, update, same):
    one = job("alpaca_eval", "alpaca_0000")
    before = jobs.key(one, "gpt-4o")
    assert jobs.key(job("alpaca_eval", "alpaca_0000", reply="another reply"), "gpt-4o") != before
    pin = config.ALPACA_EVAL_JUDGES["gpt-4o"]
    monkeypatch.setitem(config.ALPACA_EVAL_JUDGES, "gpt-4o", pin.model_copy(update=update))
    assert (jobs.key(one, "gpt-4o") == before) is same


def test_the_smoke_run_is_sixteen_calls_on_both_orders_both_mt_bench_prompts_and_both_arena_hard_games():
    pins = [audit_dpo.config.INPUTS[name] for name in ("alpaca_eval_reference", "arena_hard_questions")]
    pins += [audit_dpo.config.RAW_INPUTS[name] for name in ("mt_bench_questions", "arena_hard_baseline")]
    if not all(pin.path.exists() for pin in pins):
        pytest.skip("the benchmarks' files not downloaded (make data)")
    smoke = judge.runs("smoke")["smoke"]
    assert [(j.prompt_id, j.turn) for j in smoke] == [
        ("alpaca_0000", 1),
        ("alpaca_0003", 1),
        ("mt_81", 1),
        ("mt_81", 2),
        ("mt_101", 1),
        ("mt_101", 2),
        ("b73a766af676460dabf4a58788c10b29", 1),
        ("b73a766af676460dabf4a58788c10b29", 2),
    ]
    assert len(smoke) * len(config.JUDGES) == 16


def test_a_call_unusable_twice_is_left_out_and_the_run_goes_on(judges):
    posts, serve, _ = judges
    refuse = lambda body: httpx.Response(400, text="bad") if body["max_tokens"] == 1 else reply(body)  # noqa: E731
    serve["answer"] = refuse
    with pytest.raises(SystemExit, match="the request was refused"):
        judge.main("all")  # the first time, it may be the settings: stop
    for _ in range(2):  # a judge stopped by the other before it sent the call meets it first on the rerun
        try:
            judge.main("all")  # the second time it is this prompt: left out as rejected, the rest go on
            break
        except SystemExit as stop:
            assert "the request was refused" in str(stop)
    for name in config.JUDGES:
        assert {x["prompt_id"] for x in logged(name, "rejected")} == {"alpaca_0000"}
        assert len(logged(name, "ok")) == 2
    sent = len(posts)
    judge.main("all")
    assert len(posts) == sent


@pytest.mark.parametrize(
    "answer",
    [
        lambda body: httpx.Response(400, text='{"error": {"code": "content_filter", "message": "filtered"}}'),
        lambda body: httpx.Response(
            200,
            json={
                "model": next(j for j in config.JUDGES.values() if j["model"] == body["model"])["served_models"][0],
                "provider": next(j for j in config.JUDGES.values() if j["model"] == body["model"])["served_provider"],
                "choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}],
            },
        ),
    ],
)
def test_a_content_filter_leaves_out_that_prompt_without_a_stop(judges, answer):
    _, serve, _ = judges
    serve["answer"] = lambda body: answer(body) if body["max_tokens"] == 1 else reply(body)
    judge.main("all")
    for name in config.JUDGES:
        assert [x["prompt_id"] for x in logged(name, "rejected")] == ["alpaca_0000"]


def test_new_judge_settings_are_judged_again(judges, monkeypatch):
    posts, _, _ = judges
    judge.main("all")
    pin = config.ALPACA_EVAL_JUDGES["gpt-4o"]
    monkeypatch.setitem(
        config.ALPACA_EVAL_JUDGES, "gpt-4o", pin.model_copy(update={"options": pin.options | {"top_logprobs": 20}})
    )
    judge.main("all")
    assert len(posts) == 7 and posts[-1]["top_logprobs"] == 20  # only gpt-4o's AlpacaEval call changed


def test_hidden_reasoning_tokens_stop_the_run(judges):
    _, serve, _ = judges

    def reasoned(body):
        answer = reply(body)
        if body["max_tokens"] == 1:
            payload = json.loads(answer.content)
            payload["usage"]["completion_tokens"] = 300  # one visible token, 299 spent reasoning
            return httpx.Response(200, json=payload)
        return answer

    serve["answer"] = reasoned
    with pytest.raises(SystemExit, match="got 300 tokens"):
        judge.main("all")


def test_a_smoke_run_fails_if_a_judgment_has_no_rating(judges):
    _, serve, _ = judges
    serve["answer"] = lambda body: reply(body, text="It is a fine answer.")
    with pytest.raises(SystemExit, match="2 unscored|4 unscored"):
        judge.main("smoke")


def test_unscored_counts_only_the_last_try_of_each_call_under_the_current_settings(judges, monkeypatch):
    _, serve, plan = judges
    serve["answer"] = lambda body: reply(body, text="It is a fine answer.")  # MT-Bench judgments with no rating
    judge.main("all")
    assert judge.unscored({RUN: plan["calls"]}) == 4  # two turns for each judge
    for name, pin in config.MT_BENCH_JUDGES.items():
        monkeypatch.setitem(config.MT_BENCH_JUDGES, name, pin.model_copy(update={"max_tokens": 2000}))
    serve["answer"] = reply
    judge.main("all")  # judged again under the new settings, now rated
    assert judge.unscored({RUN: plan["calls"]}) == 0


def test_a_retry_wait_ends_at_a_stop(monkeypatch):
    naps, stopped = [], judge.threading.Event()
    monkeypatch.setattr(openrouter.time, "sleep", naps.append)
    openrouter.pause(2, stopped)
    assert naps == [0.1] * 20
    stopped.set()
    openrouter.pause(32, stopped)
    assert len(naps) == 20


@pytest.mark.parametrize("args", [[], ["everything"]])
def test_running_the_module_without_smoke_or_all_stops_before_any_call(args, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["judge.py", *args])
    monkeypatch.setattr(openrouter, "client", lambda key_file: pytest.fail("a key was read"))
    monkeypatch.delitem(sys.modules, "audit_dpo.eval.judge", raising=False)
    with pytest.raises(SystemExit, match="usage: .* smoke\\|all"):
        runpy.run_module("audit_dpo.eval.judge", run_name="__main__")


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
    judge.main("all")
    assert len(posts) == (4 + 1) * 2 and {(p["max_tokens"], p["temperature"]) for p in posts} == {(4096, 0)}
    again = [p for p in posts if len(p["messages"]) == 3]
    assert len(again) == 2 and again[0]["messages"][1:] == [
        {"role": "assistant", "content": "Both are fine."},
        {"role": "user", "content": arena_hard.FOLLOW_UP},
    ]
    assert all(len(logged(name, "ok")) == 5 for name in config.JUDGES)
    judge.main("all")
    assert len(posts) == 10


def test_a_judgment_still_unlabelled_after_its_second_attempt_fails_the_smoke_run(judges):
    posts, serve, plan = judges
    plan["calls"] = arena_hard_calls()
    serve["answer"] = lambda body: reply(body, text="Both are fine.")
    with pytest.raises(SystemExit, match="8 unscored"):  # every game, for both judges
        judge.main("smoke")
    assert len(posts) == 4 * 2 * 2


def test_a_second_attempt_that_failed_is_sent_on_the_rerun(judges):
    posts, serve, plan = judges
    plan["calls"] = arena_hard_calls()[:1]

    def flaky(body):
        return httpx.Response(503) if len(body["messages"]) == 3 else reply(body, text="Both are fine.")

    serve["answer"] = flaky
    judge.main("all")
    assert len(posts) == (1 + 4) * 2  # the second attempt is tried 4 times, then left
    serve["answer"] = lambda body: reply(body, text="[[B>>A]]")
    judge.main("all")
    assert len(posts) == 10 + 2 and all(len(logged(name, "ok")) == 2 for name in config.JUDGES)
