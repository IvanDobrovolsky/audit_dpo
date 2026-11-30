"""Tests of benchmark_jobs.py: a run's replies become AlpacaEval's and MT-Bench's judge calls, or a stop."""

import json

import pytest

import audit_dpo.config
from experiment_02_label_swap import benchmark_jobs, config


@pytest.fixture
def pinned():
    """Skip unless AlpacaEval's and MT-Bench's pinned files are downloaded."""
    raw = ("alpaca_eval_prompt", "mt_bench_prompts", "mt_bench_reference", "mt_bench_questions")
    pins = [audit_dpo.config.INPUTS["alpaca_eval_reference"], *(audit_dpo.config.RAW_INPUTS[n] for n in raw)]
    if not all(pin.path.exists() for pin in pins):
        pytest.skip("AlpacaEval's and MT-Bench's files not downloaded (make data)")


def test_a_run_gives_805_alpaca_eval_calls_and_160_mt_bench_calls(pinned):
    jobs = benchmark_jobs.jobs(benchmark_jobs.stand_in("A reply."))
    assert [(j.benchmark, j.turn) for j in jobs].count(("alpaca_eval", 1)) == 805
    assert [(j.benchmark, j.turn) for j in jobs].count(("mt_bench", 1)) == 80
    assert [(j.benchmark, j.turn) for j in jobs].count(("mt_bench", 2)) == 80
    assert all(len(j.messages) == 2 and j.unjudged is None for j in jobs)


def test_a_reply_identical_to_the_reference_is_a_tie_without_a_call(pinned):
    generations = benchmark_jobs.stand_in("A reply.")
    first = generations["alpaca_eval"][0]
    reference = json.loads(audit_dpo.config.INPUTS["alpaca_eval_reference"].path.read_text(encoding="utf-8"))
    generations["alpaca_eval"][0] = first.model_copy(update={"responses": [reference[0]["output"]]})
    job = benchmark_jobs.alpaca_eval_jobs(generations["alpaca_eval"])[0]
    assert (job.messages, job.unjudged) == ([], 1.5)


def test_only_the_reference_categories_show_the_judge_gpt_4_s_answer(pinned):
    jobs = benchmark_jobs.mt_bench_jobs(benchmark_jobs.stand_in("A reply.")["mt_bench"])
    users = {(j.prompt_id, j.turn): j.messages[1]["content"] for j in jobs}
    categories = {f"mt_{q['question_id']}": q["category"] for q in benchmark_jobs.pinned_lines("mt_bench_questions")}
    for (prompt_id, _), user in users.items():
        shown = "Reference Answer" in user or "Reference answer" in user
        assert shown == (categories[prompt_id] in ("math", "reasoning", "coding")), prompt_id


@pytest.mark.parametrize("benchmark", ["alpaca_eval", "mt_bench"])
def test_a_prompt_other_than_the_pinned_one_stops_the_run(pinned, benchmark):
    generations = benchmark_jobs.stand_in("A reply.")
    item = generations[benchmark][3]
    generations[benchmark][3] = item.model_copy(update={"turns": ["Another question.", *item.turns[1:]]})
    with pytest.raises(SystemExit, match="not"):
        benchmark_jobs.jobs(generations)


def test_reading_a_run_stops_unless_every_item_has_its_replies(pinned, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    path = benchmark_jobs.generations_path("qwen3-0.6b", "sft", 42)
    path.parent.mkdir(parents=True)
    items = [g for group in benchmark_jobs.stand_in("A reply.").values() for g in group]
    path.write_text("".join(g.model_dump_json() + "\n" for g in items), encoding="utf-8")
    assert {k: len(v) for k, v in benchmark_jobs.read_generations(path).items()} == benchmark_jobs.COUNTS
    items[-1] = items[-1].model_copy(update={"responses": ["only turn 1"]})
    path.write_text("".join(g.model_dump_json() + "\n" for g in items), encoding="utf-8")
    with pytest.raises(SystemExit, match="lacks items or replies"):
        benchmark_jobs.read_generations(path)


def test_a_generate_py_line_keeps_each_turn_s_special_tokens():
    line = {
        "benchmark": "mt_bench",
        "prompt_id": "mt_81",
        "category": "writing",
        "turns": ["q1", "q2"],
        "responses": ["a1", "a2"],
        "response_tokens": [3, 1024],
        "finish_reasons": ["stop", "length"],
        "prompt_tokens": [20, 40],
        "special_tokens": [0, 2],
        "response_chars": [2, 2],
        "total_tokens": 1027,
        "total_chars": 4,
    }
    item = benchmark_jobs.Generation.model_validate_json(json.dumps(line))
    assert (item.special_tokens, item.response_tokens) == ([0, 2], [3, 1024])
    stand_in = {k: v for k, v in line.items() if k != "special_tokens"}  # as stand_in() writes it
    assert benchmark_jobs.Generation.model_validate(stand_in).special_tokens == []
