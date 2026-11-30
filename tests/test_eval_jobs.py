"""Tests of jobs.py: a run's replies become AlpacaEval's, MT-Bench's and Arena-Hard's judge calls, or a stop."""

import json

import pytest

import audit_dpo.config
from audit_dpo.eval import arena_hard, jobs

RAW = ("alpaca_eval_prompt", "mt_bench_prompts", "mt_bench_reference", "mt_bench_questions")
RAW += ("arena_hard_judge_config", "arena_hard_baseline")


@pytest.fixture
def pinned():
    """Skip unless the three benchmarks' pinned files are downloaded."""
    names = ("alpaca_eval_reference", "arena_hard_questions")
    pins = [*(audit_dpo.config.INPUTS[n] for n in names), *(audit_dpo.config.RAW_INPUTS[n] for n in RAW)]
    if not all(pin.path.exists() for pin in pins):
        pytest.skip("the benchmarks' files not downloaded (make data)")


def test_a_run_gives_805_alpaca_eval_calls_160_mt_bench_calls_and_1000_arena_hard_calls(pinned):
    found = jobs.jobs(jobs.stand_in("A reply."))
    assert [(j.benchmark, j.turn) for j in found].count(("alpaca_eval", 1)) == 805
    assert [(j.benchmark, j.turn) for j in found].count(("mt_bench", 1)) == 80
    assert [(j.benchmark, j.turn) for j in found].count(("mt_bench", 2)) == 80
    assert [(j.benchmark, j.turn) for j in found].count(("arena_hard", 1)) == 500
    assert [(j.benchmark, j.turn) for j in found].count(("arena_hard", 2)) == 500
    assert all(len(j.messages) == 2 and j.unjudged is None for j in found)


def test_arena_hard_s_game_1_shows_gpt_4_0314_first_and_game_2_the_reply_first(pinned):
    found = jobs.arena_hard_jobs(jobs.stand_in("A reply.")["arena_hard"])
    questions = jobs.arena_hard_questions()
    assert [j.prompt_id for j in found[::2]] == list(questions.question_id) == [j.prompt_id for j in found[1::2]]
    baseline = jobs.pinned_lines("arena_hard_baseline")[0]
    first, second = (j.messages[1]["content"] for j in found if j.prompt_id == baseline["question_id"])
    answer = baseline["choices"][0]["turns"][0]["content"]
    a, b = "<|The Start of Assistant A's Answer|>\n", "<|The Start of Assistant B's Answer|>\n"
    assert f"{a}{answer}\n" in first and f"{b}A reply.\n" in first
    assert f"{a}A reply.\n" in second and f"{b}{answer}\n" in second
    assert found[0].messages[0]["content"].startswith("Please act as an impartial judge")


def test_a_reply_identical_to_the_reference_is_a_tie_without_a_call(pinned):
    generations = jobs.stand_in("A reply.")
    first = generations["alpaca_eval"][0]
    reference = json.loads(audit_dpo.config.INPUTS["alpaca_eval_reference"].path.read_text(encoding="utf-8"))
    generations["alpaca_eval"][0] = first.model_copy(update={"responses": [reference[0]["output"]]})
    job = jobs.alpaca_eval_jobs(generations["alpaca_eval"])[0]
    assert (job.messages, job.unjudged) == ([], 1.5)


def test_only_the_reference_categories_show_the_judge_gpt_4_s_answer(pinned):
    found = jobs.mt_bench_jobs(jobs.stand_in("A reply.")["mt_bench"])
    users = {(j.prompt_id, j.turn): j.messages[1]["content"] for j in found}
    categories = {f"mt_{q['question_id']}": q["category"] for q in jobs.pinned_lines("mt_bench_questions")}
    for (prompt_id, _), user in users.items():
        shown = "Reference Answer" in user or "Reference answer" in user
        assert shown == (categories[prompt_id] in ("math", "reasoning", "coding")), prompt_id


@pytest.mark.parametrize("benchmark", ["alpaca_eval", "mt_bench", "arena_hard"])
def test_a_prompt_other_than_the_pinned_one_stops_the_run(pinned, benchmark):
    generations = jobs.stand_in("A reply.")
    item = generations[benchmark][3]
    generations[benchmark][3] = item.model_copy(update={"turns": ["Another question.", *item.turns[1:]]})
    with pytest.raises(SystemExit, match="not"):
        jobs.jobs(generations)


def test_reading_a_run_stops_unless_every_item_has_its_replies(pinned, monkeypatch, tmp_path):
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    path = jobs.generations_path(audit_dpo.config.RUNS_DIR, "qwen3-0.6b", "sft", 42)
    path.parent.mkdir(parents=True)
    items = [g for group in jobs.stand_in("A reply.").values() for g in group]
    path.write_text("".join(g.model_dump_json() + "\n" for g in items), encoding="utf-8")
    assert {k: len(v) for k, v in jobs.read_generations(path).items()} == jobs.COUNTS
    last = max(i for i, g in enumerate(items) if g.benchmark == "mt_bench")
    items[last] = items[last].model_copy(update={"responses": ["only turn 1"]})
    path.write_text("".join(g.model_dump_json() + "\n" for g in items), encoding="utf-8")
    with pytest.raises(SystemExit, match="lacks items or replies"):
        jobs.read_generations(path)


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
    item = jobs.Generation.model_validate_json(json.dumps(line))
    assert (item.special_tokens, item.response_tokens) == ([0, 2], [3, 1024])
    stand_in = {k: v for k, v in line.items() if k != "special_tokens"}  # as stand_in() writes it
    assert jobs.Generation.model_validate(stand_in).special_tokens == []


def test_an_arena_hard_question_twice_or_missing_stops_the_run(pinned):
    items = jobs.stand_in("A reply.")["arena_hard"]
    for changed in (items[:-1], [*items[:-1], items[0]]):
        with pytest.raises(SystemExit, match="not the 500 pinned questions"):
            jobs.arena_hard_jobs(changed)


def test_a_game_with_no_label_gets_one_second_attempt_and_its_judgment_joins_both(pinned):
    job = jobs.arena_hard_jobs(jobs.stand_in("A reply.")["arena_hard"])[0]
    line = {"status": "ok", "text": "Both are fine.", "model": "m", "finish_reason": "length"}
    last = {jobs.key(job, "gpt-4o"): line}
    [again] = jobs.follow_ups([job], "gpt-4o", last)
    assert again.messages == [
        *job.messages,
        {"role": "assistant", "content": "Both are fine."},
        {"role": "user", "content": arena_hard.FOLLOW_UP},
    ]
    assert jobs.judgment(job, "gpt-4o", last) == ("to_send", None, [line])
    second = {"status": "ok", "text": "My final verdict is [[B>A]].", "model": "m", "finish_reason": "stop"}
    last[jobs.key(again, "gpt-4o")] = second
    both = "\nBoth are fine.\nMy final verdict is [[B>A]]."  # gen_judgment.py's join
    assert jobs.judgment(job, "gpt-4o", last) == ("ok", both, [line, second])
    labelled = {jobs.key(job, "gpt-4o"): line | {"text": "[[A=B]]"}}
    assert jobs.follow_ups([job], "gpt-4o", labelled) == []
    assert jobs.judgment(job, "gpt-4o", labelled) == ("ok", "\n[[A=B]]", [labelled[jobs.key(job, "gpt-4o")]])


def test_a_run_with_no_arena_hard_replies_yet_is_judged_on_the_rest_and_a_part_of_them_stops(
    pinned, monkeypatch, tmp_path
):
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    path = jobs.generations_path(audit_dpo.config.RUNS_DIR, "qwen3-0.6b", "sft", 42)
    path.parent.mkdir(parents=True)
    generations = jobs.stand_in("A reply.")
    items = [*generations["alpaca_eval"], *generations["mt_bench"]]
    path.write_text("".join(g.model_dump_json() + "\n" for g in items), encoding="utf-8")
    found = jobs.read_generations(path)
    assert found["arena_hard"] == [] and {j.benchmark for j in jobs.jobs(found)} == {"alpaca_eval", "mt_bench"}
    items += generations["arena_hard"][:10]
    path.write_text("".join(g.model_dump_json() + "\n" for g in items), encoding="utf-8")
    with pytest.raises(SystemExit, match="lacks items or replies"):
        jobs.read_generations(path)
