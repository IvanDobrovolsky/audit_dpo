"""End to end with fake judges: pulled replies are judged, then scored into the per-prompt tables and the results."""

import json
import math

import httpx
import numpy as np
import pandas as pd
import pytest
import sklearn
from eval_fakes import SENT, cap, served, stand_in

import audit_dpo.config
from audit_dpo import openai_api, openrouter
from audit_dpo.eval import alpaca_eval, arena_hard, config, jobs, judge, mt_bench, score

REPLY = "A reply of our model."
SLOW = "ABC notation"  # the Arena-Hard question whose games the fake judge first answers with no label


@pytest.fixture
def pulled(monkeypatch, tmp_path):
    """Pull one run's replies into runs/: instruction 1 is its reference word for word, mt_81's turn 2 blank."""
    names = ("alpaca_eval_prompt", "mt_bench_prompts", "mt_bench_reference", "mt_bench_questions")
    names += ("arena_hard_judge_config", "arena_hard_baseline")
    pins = [audit_dpo.config.INPUTS[n] for n in ("alpaca_eval_reference", "alpaca_eval_gamed", "arena_hard_questions")]
    if not all(pin.path.exists() for pin in [*pins, *(audit_dpo.config.RAW_INPUTS[n] for n in names)]):
        pytest.skip("the benchmarks' files not downloaded (make data)")
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "EVAL", tmp_path / "runs" / "eval")
    monkeypatch.setattr(score, "OUT", tmp_path / "results" / "eval_benchmarks.csv")
    monkeypatch.setattr(jobs, "check_extends_pinned", lambda root: None)  # its stand-in sits where a published run is
    monkeypatch.setattr(config, "ARENA_HARD_MODELS", ("qwen3-0.6b",))  # its Arena-Hard-Auto replies are judged
    monkeypatch.setattr(judge, "arena_hard_waits", lambda pulled, model: [])  # and their turn has come
    generations = stand_in(REPLY)
    reference = json.loads(audit_dpo.config.INPUTS["alpaca_eval_reference"].path.read_text(encoding="utf-8"))
    alpaca = [
        g.model_copy(update={"response_tokens": [5], "finish_reasons": ["stop"], "special_tokens": [i % 5 // 4]})
        for i, g in enumerate(generations["alpaca_eval"])
    ]
    alpaca[1] = alpaca[1].model_copy(update={"responses": [reference[1]["output"]]})
    mt = [
        g.model_copy(
            update={"response_tokens": [5, 1024], "finish_reasons": ["stop", "length"], "special_tokens": [0, 2]}
        )
        for g in generations["mt_bench"]
    ]
    blank = next(i for i, g in enumerate(mt) if g.prompt_id == "mt_81")
    mt[blank] = mt[blank].model_copy(update={"responses": [REPLY, " \n"]})
    arena = [
        g.model_copy(
            update={"response_tokens": [4096 if i < 50 else 7], "finish_reasons": ["length" if i < 50 else "stop"]}
        )
        for i, g in enumerate(generations["arena_hard"])
    ]
    path = jobs.generations_path(audit_dpo.config.RUNS_DIR, "qwen3-0.6b", "sft", 42)
    path.parent.mkdir(parents=True)
    path.write_text("".join(g.model_dump_json() + "\n" for g in [*alpaca, *mt, *arena]), encoding="utf-8")


def arena_hard_reply(body):
    """Return a fake Arena-Hard judgment: our reply wins as B and ties as A; the SLOW question's first has no label."""
    user = body["messages"][1]["content"]
    if SLOW in user and len(body["messages"]) == 2:
        return "Both answers have merit."
    return "[[A=B]]" if user.index(REPLY) < user.index("<|The Start of Assistant B's Answer|>") else "[[B>A]]"


def fake_judge(body):
    """Answer as a fake judge: AlpacaEval prefers our reply at 0.9 wherever it is, MT-Bench rates turns 7 and 5."""
    user, alpaca = body["messages"][-1]["content"], "top_logprobs" in body
    tokens = {"prompt_tokens": 1000, "completion_tokens": cap(body) if alpaca else 40}  # any hidden tokens, then one
    head = served(body) | {"usage": {"cost": 0.001, **tokens}}
    if cap(body) == 4096:
        return httpx.Response(200, json=head | {"choices": [{"message": {"content": arena_hard_reply(body)}}]})
    if alpaca:
        ours = "m" if user.index(f'"""{REPLY}"""') < user.index('"model_identifier": "M"') else "M"
        other = "M" if ours == "m" else "m"
        top = [{"token": ours, "logprob": math.log(0.9)}, {"token": other, "logprob": math.log(0.1)}]
        top += [{"token": f"x{i}", "logprob": -20.0} for i in range(body["top_logprobs"] - 2)]
        logprobs = {"content": [{"token": ours, "logprob": math.log(0.9), "top_logprobs": top}]}
        return httpx.Response(200, json=head | {"choices": [{"message": {"content": ours}, "logprobs": logprobs}]})
    rating = 5 if "<|The Start of Assistant A's Conversation with User|>" in user else 7
    return httpx.Response(200, json=head | {"choices": [{"message": {"content": f"Fine. [[{rating}]]"}}]})


def arena_hard_holds(row):
    """Check a run's Arena-Hard results and table: a win and a tie per question, SLOW's games after a second try."""
    assert row.ah_win_rate == pytest.approx(75, abs=1e-5)  # a win and a tie per question: (2 + 1) / 4
    assert row.ah_ci95_low < 75 < row.ah_ci95_high and (row.ah_n_verdicts, row.ah_n_second_attempts) == (1000, 2)
    assert (row.ah_n_no_verdict, row.ah_n_rejected, row.ah_n_unanswered) == (0, 0, 0)
    assert (row.ah_reply_tokens_mean, row.ah_share_at_cap) == ((50 * 4096 + 450 * 7) / 500, 0.1)
    arena = pd.read_parquet(config.EVAL / "judgments_arena_hard.parquet")
    assert len(arena) == 1000 * len(SENT) and set(arena.verdict) == {"A=B", "B>A"} and arena.status.eq("ok").all()
    assert arena.groupby(["judge", "game"]).verdict.agg(set).to_dict() == {
        (name, game): {"B>A" if game == 1 else "A=B"} for name in SENT for game in (1, 2)
    }
    assert list(arena.question_index[arena.judge == "gpt-6-luna"]) == [i // 2 for i in range(1000)]
    mine = arena[arena.judge == "gpt-6-luna"].assign(model="m")
    assert arena_hard.model_win_rate(arena_hard.battles(mine)) == pytest.approx(row.ah_win_rate, abs=1e-6)  # again


def serve(monkeypatch, handle):
    """Answer every call, on OpenRouter or OpenAI's own API, with handle."""
    for api in (openrouter, openai_api):
        monkeypatch.setattr(api, "client", lambda key_file: httpx.Client(transport=httpx.MockTransport(handle)))


def test_the_results_hold_each_judge_s_scores_and_the_replies_lengths(pulled, monkeypatch):
    posts = []

    def handle(request):
        body = json.loads(request.content)
        posts.append(body)
        return fake_judge(body)

    serve(monkeypatch, handle)
    judge.main()
    assert len(posts) == (804 + 160 + 1000 + 2) * len(SENT)  # instruction 1 is a tie with no call; SLOW needs 2 more
    score.main()
    results = pd.read_csv(score.OUT)
    assert list(results.judge) == SENT and results.complete.all()  # retired GPT-4o logged no call: no row
    row = results.iloc[0]
    assert row.ae_win_rate == pytest.approx(100 * (804 * 0.9 + 0.5) / 805, abs=1e-5)
    assert (row.ae_n_total, row.ae_n_missing) == (805, 0)
    assert 0 < row.ae_lc_win_rate < 100
    assert (row.mt_turn_1, row.mt_turn_2, row.mt_average, row.mt_n_rated) == (7, 5, 6, 160)
    assert (row.mt_n_unrated, row.mt_n_rejected, row.mt_n_unanswered) == (0, 0, 0)
    assert (row.ae_reply_tokens_mean, row.mt_turn_1_reply_tokens_mean, row.mt_turn_2_reply_tokens_mean) == (5, 5, 1024)
    assert (row.ae_share_at_cap, row.mt_turn_1_share_at_cap, row.mt_turn_2_share_at_cap) == (0, 0, 1)
    assert row.mt_turn_1_reply_chars_mean == len(REPLY) > row.mt_turn_2_reply_chars_mean
    assert (row.ae_share_special_tokens, row.mt_share_special_tokens) == (161 / 805, 0.5)
    assert (row.ae_share_empty, row.mt_share_empty) == (0, 1 / 160)
    assert (row.numpy, row.scikit_learn) == (np.__version__, sklearn.__version__)
    assert "platform" not in row  # the folds are the same on every platform
    arena_hard_holds(row)
    alpaca = pd.read_parquet(config.EVAL / "judgments_alpaca_eval.parquet")
    assert len(alpaca) == 805 * len(SENT) and alpaca.loc[alpaca.alpaca_index == 1, "status"].eq("unjudged").all()
    assert set(alpaca[["model", "arm", "seed"]].itertuples(index=False, name=None)) == {("qwen3-0.6b", "sft", 42)}
    mine = alpaca[alpaca.judge == "gpt-6-luna"]  # the tables give the results again, as the Q3 analysis uses them
    gamed = pd.read_csv(audit_dpo.config.INPUTS["alpaca_eval_gamed"].path)
    lc, _, c = alpaca_eval.lc_win_rate(mine, gamed)
    assert (lc, c) == (pytest.approx(row.ae_lc_win_rate, abs=1e-5), pytest.approx(row.ae_lc_c, abs=1e-6))
    mt = pd.read_parquet(config.EVAL / "judgments_mt_bench.parquet")
    assert mt_bench.scores(mt[mt.judge == "gpt-6-luna"])["average"] == row.mt_average
    assert mt.reply_empty.sum() == len(SENT) and set(mt.reply_special_tokens) == {0, 2}  # one blank reply per judge


def test_an_unanswered_call_leaves_its_run_incomplete_and_its_score_missing(pulled, monkeypatch):
    def handle(request):
        body = json.loads(request.content)
        poem = "poem" in body["messages"][-1]["content"].split("## Model Outputs")[0]
        if poem and body["model"] == config.JUDGES["gpt-6-luna"]["model"]:
            return httpx.Response(503)
        if poem and "top_logprobs" not in body:  # the other judge answers MT-Bench's poem turn with no rating
            reply = fake_judge(body).json()
            reply["choices"][0]["message"]["content"] = "Fine."
            return httpx.Response(200, json=reply)
        return fake_judge(body)

    generations = stand_in(REPLY)
    unanswered = sum("poem" in g.turns[0] for g in generations["alpaca_eval"])
    unrated = sum("poem" in j.messages[-1]["content"] for j in jobs.mt_bench_jobs(generations["mt_bench"]))
    nap = openrouter.time.sleep
    serve(monkeypatch, handle)
    monkeypatch.setattr(openrouter.time, "sleep", lambda seconds: nap(0.0005))  # retries and polling, made short
    judge.main()
    score.main()
    results = pd.read_csv(score.OUT).set_index("judge")
    assert not results.loc["gpt-6-luna", "complete"] and results.loc["deepseek-v4.1-flash", "complete"]
    assert (
        0 < unanswered == results.loc["gpt-6-luna", "ae_n_missing"]
        and results.loc["deepseek-v4.1-flash", "ae_n_missing"] == 0
    )
    mt = results[["mt_n_rated", "mt_n_unrated", "mt_n_unanswered"]]
    assert mt.loc["gpt-6-luna"].tolist() == [160 - unrated, 0, unrated] and unrated > 0
    assert mt.loc["deepseek-v4.1-flash"].tolist() == [160 - unrated, unrated, 0]
    games = [j.messages[1]["content"] for j in jobs.arena_hard_jobs(generations["arena_hard"])]
    poems, slow = sum("poem" in g for g in games), sum(SLOW in g and "poem" not in g for g in games)
    arena = results[["ah_n_verdicts", "ah_n_unanswered", "ah_n_second_attempts"]]
    assert (
        arena.loc["gpt-6-luna"].tolist() == [1000 - poems, poems, slow] and poems > 0
    )  # the second judge's are answered again
    assert arena.loc["deepseek-v4.1-flash"].tolist() == [1000, 0, poems + slow]


def test_scoring_stops_with_no_pulled_replies(monkeypatch, tmp_path):
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    with pytest.raises(SystemExit, match="no pulled replies"):
        score.main()


def test_a_judge_with_no_answered_call_gets_no_scores_and_one_with_no_logged_call_no_row(pulled):
    line = {"benchmark": "mt_bench", "prompt_id": "mt_81", "turn": 1, "request": "r", "status": "error"}
    path = jobs.log_path(audit_dpo.config.RUNS_DIR, "qwen3-0.6b/sft/seed42", "gpt-6-luna")
    path.parent.mkdir(parents=True)
    openrouter.append(path, line | {"error": "HTTP 503"})  # one call tried, none answered
    score.main()  # nothing answered: only the tie has a preference
    results = pd.read_csv(score.OUT)
    assert list(results.judge) == ["gpt-6-luna"]  # GPT-4o and DeepSeek logged no call for the run
    assert results.ae_win_rate.isna().all() and results.ae_lc_win_rate.isna().all() and not results.complete.any()
    assert results.ae_lc_c.isna().all()
    assert (results.mt_n_rated == 0).all()
    tables = [pd.read_parquet(config.EVAL / f"judgments_{name}.parquet") for name in ("alpaca_eval", "mt_bench")]
    assert all(set(table.judge) == {"gpt-6-luna"} for table in tables)


def test_a_retired_judge_is_scored_only_on_the_benchmarks_it_judged_and_its_row_stays_complete(pulled, monkeypatch):
    serve(monkeypatch, answer)
    monkeypatch.setattr(config, "RETIRED", ())  # GPT-4o judged once, before it was retired
    judge.main()
    path = jobs.log_path(audit_dpo.config.RUNS_DIR, "qwen3-0.6b/sft/seed42", "gpt-4o")
    lines = path.read_text(encoding="utf-8").split("\n")
    path.write_text("\n".join(line for line in lines if '"arena_hard"' not in line), encoding="utf-8")  # never AH
    monkeypatch.setattr(config, "RETIRED", ("gpt-4o",))
    score.main()
    results = pd.read_csv(score.OUT)
    assert list(results.judge) == list(config.JUDGES) and results.complete.all()
    retired = results.judge == "gpt-4o"
    assert results[retired].ah_win_rate.isna().all() and results[~retired].ah_win_rate.notna().all()
    assert (results.mt_n_rated == 160).all()
    assert "gpt-4o" not in set(pd.read_parquet(config.EVAL / "judgments_arena_hard.parquet").judge)


def test_a_judge_that_began_a_model_gets_a_row_for_each_of_its_runs_and_one_it_has_not_reached_is_incomplete(
    pulled, logs
):
    first = jobs.generations_path(audit_dpo.config.RUNS_DIR, "qwen3-0.6b", "sft", 42)
    second = jobs.generations_path(audit_dpo.config.RUNS_DIR, "qwen3-0.6b", "full_dpo", 42)
    second.parent.mkdir(parents=True)
    second.write_bytes(first.read_bytes())
    line = {"benchmark": "mt_bench", "prompt_id": "mt_81", "turn": 1, "request": "r", "status": "error"}
    path = jobs.log_path(audit_dpo.config.RUNS_DIR, "qwen3-0.6b/sft/seed42", "gpt-6-luna")
    path.parent.mkdir(parents=True)
    openrouter.append(path, line | {"error": "HTTP 503"})  # GPT-6 Luna began qwen3-0.6b; DeepSeek did not
    score.main()
    results = pd.read_csv(score.OUT)
    assert list(zip(results.arm, results.judge, strict=True)) == [("sft", "gpt-6-luna"), ("full_dpo", "gpt-6-luna")]
    assert not results.complete.any()
    assert "gpt-6-luna has judged other qwen3-0.6b runs but not qwen3-0.6b/full_dpo/seed42 yet" in "\n".join(logs())


def test_a_run_with_no_arena_hard_replies_is_scored_on_the_rest_and_complete(pulled, monkeypatch):
    path = jobs.generations_path(audit_dpo.config.RUNS_DIR, "qwen3-0.6b", "sft", 42)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("".join(line + "\n" for line in lines if '"arena_hard"' not in line), encoding="utf-8")
    serve(monkeypatch, answer)
    judge.main()
    score.main()
    results = pd.read_csv(score.OUT)
    assert list(results.judge) == SENT and results.ae_win_rate.notna().all() and results.complete.all()
    assert (results.mt_n_rated == 160).all()
    assert "ah_win_rate" not in results and not (config.EVAL / "judgments_arena_hard.parquet").exists()


def answer(request):
    """Answer a request as the fake judge does."""
    return fake_judge(json.loads(request.content))
