"""End to end with fake judges: pulled replies are judged, then scored into the per-prompt tables and the results."""

import json
import math

import httpx
import numpy as np
import pandas as pd
import pytest
import sklearn

import audit_dpo.config
from audit_dpo import openrouter
from experiment_02_label_swap import (
    alpaca_eval_protocol,
    benchmark_jobs,
    config,
    judge_benchmarks,
    mt_bench_protocol,
    score_benchmarks,
)

REPLY = "A reply of our model."


@pytest.fixture
def pulled(monkeypatch, tmp_path):
    """Pull one run's replies into runs/exp2: instruction 1 is its reference word for word, mt_81's turn 2 blank."""
    names = ("alpaca_eval_prompt", "mt_bench_prompts", "mt_bench_reference", "mt_bench_questions")
    pins = [audit_dpo.config.INPUTS[n] for n in ("alpaca_eval_reference", "alpaca_eval_gamed")]
    if not all(pin.path.exists() for pin in [*pins, *(audit_dpo.config.RAW_INPUTS[n] for n in names)]):
        pytest.skip("AlpacaEval's and MT-Bench's files not downloaded (make data)")
    for name, folder in (("RUNS_DIR", "runs"), ("EVAL", "runs/eval"), ("RESULTS", "results")):
        monkeypatch.setattr(config, name, tmp_path / folder)
    generations = benchmark_jobs.stand_in(REPLY)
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
    path = benchmark_jobs.generations_path("qwen3-0.6b", "sft", 42)
    path.parent.mkdir(parents=True)
    path.write_text("".join(g.model_dump_json() + "\n" for g in [*alpaca, *mt]), encoding="utf-8")


def judge(body):
    """Answer as a fake judge: AlpacaEval prefers our reply at 0.9 wherever it is, MT-Bench rates turns 7 and 5."""
    pin = next(j for j in config.JUDGES.values() if j["model"] == body["model"])
    user = body["messages"][-1]["content"]
    head = {"model": pin["served_models"][0], "provider": pin["served_provider"], "usage": {"cost": 0.001}}
    if body["max_tokens"] == 1:
        ours = "m" if user.index(f'"""{REPLY}"""') < user.index('"model_identifier": "M"') else "M"
        other = "M" if ours == "m" else "m"
        top = [{"token": ours, "logprob": math.log(0.9)}, {"token": other, "logprob": math.log(0.1)}]
        logprobs = {"content": [{"token": ours, "logprob": math.log(0.9), "top_logprobs": top}]}
        return httpx.Response(200, json=head | {"choices": [{"message": {"content": ours}, "logprobs": logprobs}]})
    rating = 5 if "<|The Start of Assistant A's Conversation with User|>" in user else 7
    return httpx.Response(200, json=head | {"choices": [{"message": {"content": f"Fine. [[{rating}]]"}}]})


def test_the_results_hold_each_judge_s_scores_and_the_replies_lengths(pulled, monkeypatch):
    posts = []

    def handle(request):
        body = json.loads(request.content)
        posts.append(body)
        return judge(body)

    monkeypatch.setattr(openrouter, "client", lambda key_file: httpx.Client(transport=httpx.MockTransport(handle)))
    judge_benchmarks.main("all")
    assert len(posts) == (804 + 160) * 2  # instruction 1 is a tie with no call
    score_benchmarks.main()
    results = pd.read_csv(config.RESULTS / "benchmarks.csv")
    assert list(results.judge) == list(config.JUDGES) and results.complete.all()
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
    assert {row.numpy, row.scikit_learn} == {np.__version__, sklearn.__version__} and "-" in row.platform
    alpaca = pd.read_parquet(config.EVAL / "judgments_alpaca_eval.parquet")
    assert len(alpaca) == 805 * 2 and alpaca.loc[alpaca.alpaca_index == 1, "status"].eq("unjudged").all()
    assert set(alpaca[["model", "arm", "seed"]].itertuples(index=False, name=None)) == {("qwen3-0.6b", "sft", 42)}
    mine = alpaca[alpaca.judge == "gpt-4o"]  # the tables give the results again, as the Q3 analysis will use them
    gamed = pd.read_csv(audit_dpo.config.INPUTS["alpaca_eval_gamed"].path)
    assert alpaca_eval_protocol.lc_win_rate(mine, gamed)[0] == pytest.approx(row.ae_lc_win_rate, abs=1e-5)
    mt = pd.read_parquet(config.EVAL / "judgments_mt_bench.parquet")
    assert mt_bench_protocol.scores(mt[mt.judge == "gpt-4o"])["average"] == row.mt_average
    assert mt.reply_empty.sum() == 2 and set(mt.reply_special_tokens) == {0, 2}  # one blank reply, for each judge


def test_an_unanswered_call_leaves_its_run_incomplete_and_its_score_missing(pulled, monkeypatch):
    def handle(request):
        body = json.loads(request.content)
        poem = "poem" in body["messages"][-1]["content"].split("## Model Outputs")[0]
        if poem and body["model"] == config.JUDGES["gpt-4o"]["model"]:
            return httpx.Response(503)
        if poem and body["max_tokens"] > 1:  # Grok answers MT-Bench's poem turn with no rating
            reply = judge(body).json()
            reply["choices"][0]["message"]["content"] = "Fine."
            return httpx.Response(200, json=reply)
        return judge(body)

    generations = benchmark_jobs.stand_in(REPLY)
    unanswered = sum("poem" in g.turns[0] for g in generations["alpaca_eval"])
    unrated = sum("poem" in j.messages[-1]["content"] for j in benchmark_jobs.mt_bench_jobs(generations["mt_bench"]))
    nap = openrouter.time.sleep
    monkeypatch.setattr(openrouter, "client", lambda key_file: httpx.Client(transport=httpx.MockTransport(handle)))
    monkeypatch.setattr(openrouter.time, "sleep", lambda seconds: nap(0.0005))  # retries and polling, made short
    judge_benchmarks.main("all")
    score_benchmarks.main()
    results = pd.read_csv(config.RESULTS / "benchmarks.csv").set_index("judge")
    assert not results.loc["gpt-4o", "complete"] and results.loc["grok-4.20", "complete"]
    assert 0 < unanswered == results.loc["gpt-4o", "ae_n_missing"] and results.loc["grok-4.20", "ae_n_missing"] == 0
    mt = results[["mt_n_rated", "mt_n_unrated", "mt_n_unanswered"]]
    assert mt.loc["gpt-4o"].tolist() == [160 - unrated, 0, unrated] and unrated > 0
    assert mt.loc["grok-4.20"].tolist() == [160 - unrated, unrated, 0]


def test_scoring_stops_with_no_pulled_replies(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    with pytest.raises(SystemExit, match="no pulled replies"):
        score_benchmarks.main()


def test_a_judge_with_no_calls_yet_gets_no_scores(pulled):
    score_benchmarks.main()  # nothing judged: only the tie has a preference
    results = pd.read_csv(config.RESULTS / "benchmarks.csv")
    assert results.ae_win_rate.isna().all() and results.ae_lc_win_rate.isna().all() and not results.complete.any()
    assert (results.mt_n_rated == 0).all()
