"""Tests of mt_bench.py: the prompt for each turn, the rating rule and the scores, against FastChat's own."""

import json
import re
import string

import pandas as pd
import pytest

import audit_dpo.config
from audit_dpo import openrouter
from audit_dpo.eval import config, mt_bench

PROMPT = mt_bench.JudgePrompt(
    name="single-math-v1-multi-turn",
    system_prompt="Judge.",
    prompt_template="Q1 {question_1} A1 {answer_1} R1 {ref_answer_1} Q2 {question_2} A2 {answer_2} R2 {ref_answer_2}",
    output_format="[[rating]]",
)


@pytest.mark.parametrize(
    "category,turn,name",
    [("math", 1, "single-math-v1"), ("coding", 2, "single-math-v1-multi-turn"), ("writing", 1, "single-v1")]
    + [("reasoning", 2, "single-math-v1-multi-turn"), ("stem", 2, "single-v1-multi-turn")],
)
def test_the_reference_categories_and_turn_2_pick_their_prompts(category, turn, name):
    assert mt_bench.template_name(category, turn) == name


def test_turn_2_shows_both_turns_and_both_references():
    sent = mt_bench.messages({PROMPT.name: PROMPT}, "math", 2, ["q1", "q2"], ["a1", "a2"], ["r1", "r2"])
    assert sent == [
        {"role": "system", "content": "Judge."},
        {"role": "user", "content": "Q1 q1 A1 a1 R1 r1 Q2 q2 A2 a2 R2 r2"},
    ]


def test_turn_1_fills_the_question_and_its_answer_and_only_the_reference_categories_get_a_reference():
    prompts = {
        "single-v1": PROMPT.model_copy(update={"name": "single-v1", "prompt_template": "[{question}] [{answer}]"}),
        "single-math-v1": PROMPT.model_copy(
            update={"name": "single-math-v1", "prompt_template": "{answer} {ref_answer_1}"}
        ),
    }
    sent = mt_bench.messages(prompts, "writing", 1, ["q1", "q2"], ["a1", "a2"], ["r1", "r2"])
    assert sent[1]["content"] == "[q1] [a1]"
    sent = mt_bench.messages(prompts, "math", 1, ["q1", "q2"], ["a1", "a2"], ["r1", "r2"])
    assert sent[1]["content"] == "a1 r1"


@pytest.mark.parametrize(
    "judgment,expected",
    [("Good. Rating: [[8]]", 8.0), ("[[7.5]]", 7.5), ("I give [9] overall", 9.0), ("[[10]] then [[3]]", 10.0)]
    + [("Rating: [5] and [[6]]", 6.0), ("Rating: 8/10", -1.0), ("[[eight]]", -1.0), (None, -1.0)],
)
def test_the_rating_is_the_first_double_bracketed_number_else_the_first_bracketed_one(judgment, expected):
    assert mt_bench.rating(judgment) == expected


def test_the_scores_are_turn_means_without_the_unrated():
    rated = pd.DataFrame({"turn": [1, 1, 2, 2, 2], "rating": [8.0, 6.0, 9.0, -1.0, 5.0]})
    assert mt_bench.scores(rated) == {
        "turn_1": 7.0,
        "turn_2": 7.0,
        "average": 7.0,
        "n_rated": 4,
    }


ROUTE = {"allow_fallbacks": False, "require_parameters": True, "data_collection": "deny", "zdr": True}
FIXED = {"plugins": [{"id": "context-compression", "enabled": False}], "usage": {"include": True}}
GPT_4O = {"model": "openai/gpt-4o-2024-08-06", "provider": {"only": ["azure"], **ROUTE}} | FIXED
DEEPSEEK = (
    {"model": "deepseek/deepseek-v4.1-flash-1214", "provider": {"only": ["coreweave/fp8"], **ROUTE}}
    | FIXED
    | {"reasoning": {"effort": "none"}}
)
HY4 = (
    {"model": "tencent/hy4-flash", "provider": {"only": ["pearl-research/fp8"], **ROUTE}}
    | FIXED
    | {"reasoning": {"effort": "none"}}
)
GPT_4O["provider"]["max_price"] = {"prompt": "2.5", "completion": "10"}
DEEPSEEK["provider"]["max_price"] = {"prompt": "0.15", "completion": "0.6"}
HY4["provider"]["max_price"] = {"prompt": "0.05", "completion": "0.2"}
ALPACA = {"max_tokens": 1, "temperature": 1, "top_p": 1, "logprobs": True, "top_logprobs": 5}
MT = {"max_tokens": 2048, "temperature": 0}


@pytest.mark.parametrize(
    "judges,name,body",
    [
        ("ALPACA_EVAL_JUDGES", "gpt-4o", GPT_4O | ALPACA),
        ("ALPACA_EVAL_JUDGES", "deepseek-v4.1-flash", DEEPSEEK | ALPACA),
        ("ALPACA_EVAL_JUDGES", "hy4-flash", HY4 | ALPACA),
    ]
    + [("MT_BENCH_JUDGES", "gpt-4o", GPT_4O | MT), ("MT_BENCH_JUDGES", "deepseek-v4.1-flash", DEEPSEEK | MT)]
    + [("MT_BENCH_JUDGES", "hy4-flash", HY4 | MT), ("ARENA_HARD_JUDGES", "hy4-flash", HY4 | MT | {"max_tokens": 4096})],
)
def test_each_benchmark_judge_sends_exactly_its_pinned_body(judges, name, body):
    sent = openrouter.request_body(getattr(config, judges)[name], [{"role": "user", "content": "u"}])
    assert sent == body | {"messages": [{"role": "user", "content": "u"}]}


def pinned(name):
    """Return a pinned MT-Bench file's lines as JSON, or skip if MT-Bench's files are not downloaded."""
    names = ("mt_bench_prompts", "mt_bench_reference", "mt_bench_questions", "mt_bench_check")
    if not all(audit_dpo.config.RAW_INPUTS[n].path.exists() for n in names):
        pytest.skip("MT-Bench's files not downloaded (make data)")
    return [
        json.loads(line) for line in audit_dpo.config.RAW_INPUTS[name].path.read_text(encoding="utf-8").splitlines()
    ]


def answers_in(prompt, user_prompt, known):
    """Return the answers a filled prompt holds, given every other slot's text; None if the rest does not match."""
    parts = []
    for literal, field, _, _ in string.Formatter().parse(prompt.prompt_template):
        parts.append(re.escape(literal))
        if field is not None:
            parts.append(f"(?P<{field}>.*)" if field.startswith("answer") else re.escape(known[field]))
    found = re.fullmatch("".join(parts), user_prompt, flags=re.DOTALL)
    return found.groupdict() if found else None


def test_our_prompts_are_fastchat_s_for_every_published_judgment():
    questions = {q["question_id"]: q for q in pinned("mt_bench_questions")}  # skips without the files
    prompts = mt_bench.judge_prompts(audit_dpo.config.RAW_INPUTS["mt_bench_prompts"].path.read_text("utf-8"))
    references = {r["question_id"]: r["choices"][0]["turns"] for r in pinned("mt_bench_reference")}
    judged = pinned("mt_bench_check")
    for row in judged:
        q = questions[row["question_id"]]
        name = mt_bench.template_name(q["category"], row["turn"])
        assert row["judge"] == ["gpt-4", name]
        reference = references.get(row["question_id"])
        known = {"question": q["turns"][0], "question_1": q["turns"][0], "question_2": q["turns"][1]}
        known |= {"ref_answer_1": reference[0], "ref_answer_2": reference[1]} if reference else {}
        slots = answers_in(prompts[name], row["user_prompt"], known)
        answers = [slots["answer"]] if row["turn"] == 1 else [slots["answer_1"], slots["answer_2"]]
        sent = mt_bench.messages(prompts, q["category"], row["turn"], q["turns"], answers, reference)
        assert sent[1]["content"] == row["user_prompt"] and sent[0]["content"] == prompts[name].system_prompt
    assert len(judged) == 5440


def test_our_ratings_and_scores_are_fastchat_s():
    judged = pd.DataFrame(pinned("mt_bench_check"))
    ours = judged.judgment.map(mt_bench.rating)
    assert (ours == judged.score.astype(float)).all()
    gpt4 = judged.assign(rating=ours)[judged.model == "gpt-4"]
    # gpt-4's MT-Bench scores, computed the same way from the pinned judgments' own score column
    assert mt_bench.scores(gpt4) == pytest.approx(
        {"turn_1": 8.95625, "turn_2": 9.025, "average": 8.990625, "n_rated": 160}
    )
