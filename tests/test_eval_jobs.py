"""Tests of jobs.py: a run's replies become AlpacaEval's, MT-Bench's and Arena-Hard's judge calls, or a stop."""

import json

import pytest
from eval_fakes import stand_in

import audit_dpo.config
from audit_dpo.eval import arena_hard, config, jobs

RAW = ("alpaca_eval_prompt", "mt_bench_prompts", "mt_bench_reference", "mt_bench_questions")
RAW += ("arena_hard_judge_config", "arena_hard_baseline")
RUN = "qwen3-1.7b/audit_dpo/seed42"
LOGS = [f"eval/{judge}/qwen3-1.7b_audit_dpo_seed42.jsonl" for judge in config.JUDGES]
PUBLISHED = {  # one run's files in the pinned eval revision
    f"{RUN}/generations.jsonl": '{"prompt_id": "alpaca_0000"}\n{"prompt_id": "mt_81"}\n',
    f"{RUN}/gen_summary.json": '{"arm": "audit_dpo"}\n',
    **{log: '{"status": "error"}\n{"status": "ok"}\n' for log in LOGS},
}
CHANGES = {  # a changed reply line with a line added after it, a changed summary, a shortened log and a missing one
    f"{RUN}/generations.jsonl": '{"prompt_id": "alpaca_0000"}\n{"prompt_id": "mt_82"}\n{"prompt_id": "arena"}\n',
    f"{RUN}/gen_summary.json": '{"arm": "sft"}\n',
    LOGS[0]: '{"status": "error"}\n',
    LOGS[1]: None,
}


@pytest.fixture
def pinned():
    """Skip unless the three benchmarks' pinned files are downloaded."""
    names = ("alpaca_eval_reference", "arena_hard_questions")
    pins = [*(audit_dpo.config.INPUTS[n] for n in names), *(audit_dpo.config.RAW_INPUTS[n] for n in RAW)]
    if not all(pin.path.exists() for pin in pins):
        pytest.skip("the benchmarks' files not downloaded (make data)")


def test_a_run_gives_805_alpaca_eval_calls_160_mt_bench_calls_and_1000_arena_hard_calls(pinned):
    found = jobs.jobs(stand_in("A reply."))
    assert [(j.benchmark, j.turn) for j in found].count(("alpaca_eval", 1)) == 805
    assert [(j.benchmark, j.turn) for j in found].count(("mt_bench", 1)) == 80
    assert [(j.benchmark, j.turn) for j in found].count(("mt_bench", 2)) == 80
    assert [(j.benchmark, j.turn) for j in found].count(("arena_hard", 1)) == 500
    assert [(j.benchmark, j.turn) for j in found].count(("arena_hard", 2)) == 500
    assert all(len(j.messages) == 2 and j.unjudged is None for j in found)


def test_arena_hard_s_game_1_shows_gpt_4_0314_first_and_game_2_the_reply_first(pinned):
    found = jobs.arena_hard_jobs(stand_in("A reply.")["arena_hard"])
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
    generations = stand_in("A reply.")
    first = generations["alpaca_eval"][0]
    reference = json.loads(audit_dpo.config.INPUTS["alpaca_eval_reference"].path.read_text(encoding="utf-8"))
    generations["alpaca_eval"][0] = first.model_copy(update={"responses": [reference[0]["output"]]})
    job = jobs.alpaca_eval_jobs(generations["alpaca_eval"])[0]
    assert (job.messages, job.unjudged) == ([], 1.5)


def test_only_the_reference_categories_show_the_judge_gpt_4_s_answer(pinned):
    found = jobs.mt_bench_jobs(stand_in("A reply.")["mt_bench"])
    users = {(j.prompt_id, j.turn): j.messages[1]["content"] for j in found}
    categories = {f"mt_{q['question_id']}": q["category"] for q in jobs.pinned_lines("mt_bench_questions")}
    for (prompt_id, _), user in users.items():
        shown = "Reference Answer" in user or "Reference answer" in user
        assert shown == (categories[prompt_id] in ("math", "reasoning", "coding")), prompt_id


@pytest.mark.parametrize("benchmark", ["alpaca_eval", "mt_bench", "arena_hard"])
def test_a_prompt_other_than_the_pinned_one_stops_the_run(pinned, benchmark):
    generations = stand_in("A reply.")
    item = generations[benchmark][3]
    generations[benchmark][3] = item.model_copy(update={"turns": ["Another question.", *item.turns[1:]]})
    with pytest.raises(SystemExit, match="not"):
        jobs.jobs(generations)


def test_reading_a_run_stops_unless_every_item_has_its_replies(pinned, monkeypatch, tmp_path):
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    path = jobs.generations_path(audit_dpo.config.RUNS_DIR, "qwen3-0.6b", "sft", 42)
    path.parent.mkdir(parents=True)
    items = [g for group in stand_in("A reply.").values() for g in group]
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
    items = stand_in("A reply.")["arena_hard"]
    for changed in (items[:-1], [*items[:-1], items[0]]):
        with pytest.raises(SystemExit, match="not the 500 pinned questions"):
            jobs.arena_hard_jobs(changed)


def test_a_game_with_no_label_gets_one_second_attempt_and_its_judgment_joins_both(pinned):
    job = jobs.arena_hard_jobs(stand_in("A reply.")["arena_hard"])[0]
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


def test_a_run_with_no_arena_hard_replies_is_judged_on_the_rest_and_a_part_of_them_stops(pinned, monkeypatch, tmp_path):
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    path = jobs.generations_path(audit_dpo.config.RUNS_DIR, "qwen3-0.6b", "sft", 42)
    path.parent.mkdir(parents=True)
    generations = stand_in("A reply.")
    items = [*generations["alpaca_eval"], *generations["mt_bench"]]
    path.write_text("".join(g.model_dump_json() + "\n" for g in items), encoding="utf-8")
    found = jobs.read_generations(path)
    assert found["arena_hard"] == [] and {j.benchmark for j in jobs.jobs(found)} == {"alpaca_eval", "mt_bench"}
    items += generations["arena_hard"][:10]
    path.write_text("".join(g.model_dump_json() + "\n" for g in items), encoding="utf-8")
    with pytest.raises(SystemExit, match="lacks items or replies"):
        jobs.read_generations(path)


def test_a_reply_holding_a_line_separator_stays_one_item(tmp_path):
    reply = "one\u2028two\u2029three\x85four"
    items = [
        {"benchmark": name, "prompt_id": f"{name}_{i}", "category": "c", "turns": ["Q"], "responses": [reply]}
        | {"finish_reasons": ["stop"]}
        for name in ("alpaca_eval", "mt_bench")
        for i in range(jobs.COUNTS[name])
    ]
    path = tmp_path / "generations.jsonl"
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")
    found = jobs.read_generations(path)  # generate.py writes the replies as they are, U+2028 included
    assert {name: len(found[name]) for name in jobs.COUNTS} == {"alpaca_eval": 805, "mt_bench": 80, "arena_hard": 0}
    assert {response for group in found.values() for item in group for response in item.responses} == {reply}


@pytest.fixture
def published(monkeypatch, tmp_path):
    """Pin a fake eval revision holding one run, pulled unchanged into tmp_path/runs; return that runs folder."""
    monkeypatch.setattr(audit_dpo.config, "REPO_ROOT", tmp_path)
    for root in (audit_dpo.config.REVISIONS["eval"].folder, tmp_path / "runs"):
        for name, text in PUBLISHED.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8", newline="\n")
    return tmp_path / "runs"


def change(root, name, text):
    """Rewrite a pulled file, or delete it if text is None."""
    if text is None:
        (root / name).unlink()
    else:
        (root / name).write_text(text, encoding="utf-8", newline="\n")


def test_a_pulled_run_unchanged_or_extended_passes_and_a_run_not_pulled_needs_none_of_its_files(published):
    jobs.check_extends_pinned(published)
    for name in (f"{RUN}/generations.jsonl", *LOGS):
        with (published / name).open("a", encoding="utf-8", newline="\n") as f:
            f.write('{"benchmark": "arena_hard"}\n')
    (published / RUN / "gen_summary_arena_hard.json").write_text("{}\n", encoding="utf-8")
    jobs.check_extends_pinned(published)  # Arena-Hard's replies and judge calls added after the published lines
    change(published, f"{RUN}/generations.jsonl", None)
    change(published, LOGS[0], None)
    jobs.check_extends_pinned(published)  # a run not pulled is not judged, and a file not there is not published


def test_a_shortened_log_of_a_run_not_pulled_stops_as_publish_uploads_every_log(published):
    change(published, f"{RUN}/generations.jsonl", None)
    change(published, LOGS[0], '{"status": "error"}\n')
    with pytest.raises(SystemExit, match="not as published") as stop:
        jobs.check_extends_pinned(published)
    assert [path for path in PUBLISHED if path in str(stop.value)] == [LOGS[0]]


@pytest.mark.parametrize("name", list(CHANGES))
def test_a_changed_reply_or_summary_or_a_shortened_or_missing_log_stops(published, name):
    change(published, name, CHANGES[name])
    with pytest.raises(SystemExit, match="not as published") as stop:
        jobs.check_extends_pinned(published)
    assert [path for path in PUBLISHED if path in str(stop.value)] == [name]


def test_every_file_not_as_published_is_listed_in_one_stop(published):
    for name, text in CHANGES.items():
        change(published, name, text)
    with pytest.raises(SystemExit) as stop:
        jobs.check_extends_pinned(published)
    assert [path for path in PUBLISHED if path in str(stop.value)] == list(CHANGES)


def test_no_pinned_eval_revision_stops_before_any_run_is_read(published, monkeypatch):
    other = audit_dpo.config.Revision(repo="auditdpo/eval", revision="f" * 40)  # not downloaded
    monkeypatch.setitem(audit_dpo.config.REVISIONS, "eval", other)
    with pytest.raises(SystemExit, match="run make data"):
        jobs.check_extends_pinned(published)


def test_arena_hard_replies_are_left_out_until_their_model_is_judged_on_it(monkeypatch, tmp_path):
    counts = {"alpaca_eval": 805, "mt_bench": 80, "arena_hard": 500}
    answered = {"category": "c", "turns": ["Q"], "responses": ["A"], "finish_reasons": ["stop"]}
    lines = [
        jobs.Generation(benchmark=name, prompt_id=f"{name}_{i}", **answered)
        for name, n in counts.items()
        for i in range(n)
    ]
    path = jobs.generations_path(tmp_path, "qwen3-1.7b", "sft", 42)
    path.parent.mkdir(parents=True)
    path.write_text("".join(g.model_dump_json() + "\n" for g in lines), encoding="utf-8")
    monkeypatch.setattr(config, "ARENA_HARD_MODELS", ())
    found = jobs.pulled(tmp_path)["qwen3-1.7b/sft/seed42"]
    assert {name: len(items) for name, items in found.items()} == counts | {"arena_hard": 0}
    monkeypatch.setattr(config, "ARENA_HARD_MODELS", ("qwen3-1.7b",))
    assert len(jobs.pulled(tmp_path)["qwen3-1.7b/sft/seed42"]["arena_hard"]) == 500
