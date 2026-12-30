"""Tests of arena_hard.py: the prompts, the verdicts and the win rates, against Arena-Hard-Auto's own published ones."""

import functools
import json
import math
import sys

import pandas as pd
import pytest

import audit_dpo.config
from audit_dpo import openai_api, openrouter
from audit_dpo.eval import arena_hard, config, jobs

MODELS = ("gpt-4-0613", "gpt-3.5-turbo-0125")
# show_result.py at the pinned commit, run unchanged on the pinned files with its defaults (100 rounds, weight 3,
# seed 42), each judgment file alone and both in the order glob listed them, gpt-4-0613's first: the win rate against
# gpt-4-0314 and the bounds of its 95% interval, as its --output CSV rounds them. The README's leaderboard at that
# commit, with no style control, gives the same points to its one decimal (37.9 and 23.3), from more models' files.
ALONE = {"gpt-4-0613": (37.9, 36.03, 40.22), "gpt-3.5-turbo-0125": (23.34, 21.18, 25.06)}
TOGETHER = {"gpt-4-0613": (37.9, 35.9, 40.04), "gpt-3.5-turbo-0125": (23.34, 21.21, 24.7)}


@functools.cache
def pinned(name):
    """Return a pinned Arena-Hard file's lines as JSON, or skip if Arena-Hard's files are not downloaded."""
    names = ["arena_hard_judge_config", "arena_hard_baseline", "arena_hard_question_file"]
    names += [f"arena_hard_{kind}_{model}" for kind in ("answers", "check") for model in MODELS]
    if not all(audit_dpo.config.RAW_INPUTS[n].path.exists() for n in names):
        pytest.skip("Arena-Hard's files not downloaded (make data)")
    return [json.loads(line) for line in audit_dpo.config.RAW_INPUTS[name].path.read_text("utf-8").splitlines()]


@functools.cache
def settings():
    """Return the pinned judge settings."""
    pinned("arena_hard_baseline")  # skips without the files
    return arena_hard.judge_config(audit_dpo.config.RAW_INPUTS["arena_hard_judge_config"].path.read_text("utf-8"))


@functools.cache
def games(model):
    """Return a model's published games in their file's order, each judgment, its official score and our verdict."""
    rows = [
        {"model": row["model"], "question_id": row["question_id"], "game": game + 1}
        | {"judgment": row["games"][game]["judgment"], "score": row["games"][game]["score"]}
        | {"user_prompt": row["games"][game]["user_prompt"]}
        for row in pinned(f"arena_hard_check_{model}")
        for game in (0, 1)
    ]
    found = pd.DataFrame(rows)
    return found.assign(verdict=found.judgment.map(lambda text: arena_hard.verdict(text)[0]))


def test_our_reading_of_the_judge_config_is_yaml_s_and_our_judges_use_its_settings():
    yaml = pytest.importorskip("yaml")
    ours = settings()  # skips without the files
    parsed = yaml.safe_load(audit_dpo.config.RAW_INPUTS["arena_hard_judge_config"].path.read_text("utf-8"))
    for name in ("judge_model", "baseline_model", "temperature", "max_tokens", "regex_pattern", "system_prompt"):
        assert getattr(ours, name) == parsed[name], name
    assert ours.prompt_template == parsed["prompt_template"] and len(ours.prompt_template) == 1
    assert (parsed["reference"], parsed["pairwise"], parsed["number_of_judgment_attempts"]) == (False, True, 2)
    assert ours.number_of_judgment_attempts == 2  # one second attempt, as jobs.follow_ups sends
    assert (ours.judge_model, ours.baseline_model) == ("gpt-4-1106-preview", arena_hard.BASELINE)
    assert ours.regex_pattern == arena_hard.VERDICT.pattern
    for pin in config.ARENA_HARD_JUDGES.values():
        assert (pin.max_tokens, pin.sampling) == (ours.max_tokens, {"temperature": ours.temperature})


@pytest.mark.parametrize("model", MODELS)
def test_our_prompts_are_the_official_ones_for_every_published_judgment(model):
    questions = {q["question_id"]: q["turns"][0]["content"] for q in pinned("arena_hard_question_file")}
    answer = {"gpt-4-0314": {}, model: {}}
    for name, pin in (("gpt-4-0314", "arena_hard_baseline"), (model, f"arena_hard_answers_{model}")):
        answer[name] = {a["question_id"]: a["choices"][0]["turns"][0]["content"] for a in pinned(pin)}
    found, ours = games(model), settings()
    for game in found.itertuples():
        reply, baseline = answer[model][game.question_id], answer["gpt-4-0314"][game.question_id]
        sent = arena_hard.messages(ours, questions[game.question_id], baseline, reply, game.game)
        assert sent[1]["content"] == game.user_prompt and sent[0]["content"] == ours.system_prompt
    assert len(found) == 1000


@pytest.mark.parametrize("model", MODELS)
def test_our_verdict_is_the_official_score_of_every_published_judgment(model):
    found = games(model)
    assert (found.verdict == found.score).all() and found.score.isin(arena_hard.LABELS).all()


def test_our_win_rates_are_show_result_s_on_each_published_file_alone_and_on_both():
    for model in MODELS:
        table = arena_hard.leaderboard(arena_hard.battles(games(model))).set_index("model")
        assert tuple(table.loc[model].round(2)) == ALONE[model]
        assert arena_hard.model_win_rate(arena_hard.battles(games(model))) == table.loc[model, "win_rate"]
    both = pd.concat([games(model) for model in MODELS], ignore_index=True)
    table = arena_hard.leaderboard(arena_hard.battles(both)).set_index("model")
    assert {m: tuple(table.loc[m].round(2)) for m in MODELS} == TOGETHER
    assert [round(table.loc[m, "win_rate"], 1) for m in MODELS] == [37.9, 23.3]  # the README's leaderboard


def test_the_questions_generate_py_answers_are_the_ones_the_official_judge_fills():
    official = pinned("arena_hard_question_file")
    if not audit_dpo.config.INPUTS["arena_hard_questions"].path.exists():
        pytest.skip("Arena-Hard's questions not downloaded (make data)")
    ours = jobs.arena_hard_questions()
    assert list(ours.question_id) == [q["question_id"] for q in official]
    assert list(ours.turns) == [[turn["content"] for turn in q["turns"]] for q in official]
    assert list(ours.cluster) == [q["cluster"] for q in official] and len(official) == 500


def test_the_questions_pin_is_the_revision_generate_py_reads(monkeypatch):
    from training_loader import load_training_module

    monkeypatch.setattr(sys, "argv", ["generate.py", "qwen3-0.6b"])
    pin = audit_dpo.config.INPUTS["arena_hard_questions"]
    assert (pin.repo, pin.revision) == load_training_module("config").ARENA_HARD


@pytest.mark.parametrize(
    "judgment,expected",
    [("My final verdict is [[A>>B]].", ("A>>B", False)), ("[[B>A]] so [[B>A]]", ("B>A", False))]
    + [("[[A>B]] then [[B>A]]", (None, False)), ("No label.", (None, True)), ("[[A>B]", (None, True))]
    + [("[[A>>>B]]", ("A>>>B", False)), ("[[A=B ]]", (None, True))],
)
def test_the_verdict_is_the_one_label_given_and_only_a_judgment_with_none_is_asked_again(judgment, expected):
    assert arena_hard.verdict(judgment) == expected


def test_a_label_split_over_two_attempts_does_not_count_as_one():
    assert arena_hard.verdict(arena_hard.joined(["It ends with [[A>", "B]]"])) == (None, True)
    assert arena_hard.verdict("It ends with [[A>" + "B]]") == ("A>B", False)


def test_game_1_shows_the_baseline_as_a_and_game_2_the_reply():
    ours = arena_hard.JudgeConfig(
        judge_model="j",
        baseline_model="b",
        temperature=0,
        max_tokens=1,
        regex_pattern="r",
        number_of_judgment_attempts=2,
        system_prompt="S",
        prompt_template=["Q {question_1} A {answer_1} B {answer_2}"],
    )
    assert arena_hard.messages(ours, "q {answer_2}", "base", "ours", 1)[1]["content"] == "Q q {answer_2} A base B ours"
    assert arena_hard.messages(ours, "q", "base", "ours", 2) == [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "Q q A ours B base"},
    ]


def test_a_strong_verdict_is_three_battles_and_game_2_reads_the_labels_the_other_way_round():
    played = pd.DataFrame(
        {"model": "m", "game": [1, 1, 2, 2, 2, 1], "verdict": ["A>>B", "B>A", "A>B", "A=B", None, "X"]}
    )
    found = arena_hard.battles(played)
    assert found.winner.tolist() == ["model_a"] * 3 + ["model_b", "model_b", "tie"]
    assert set(found.model_a) == {arena_hard.BASELINE} and set(found.model_b) == {"m"}


def test_the_fit_gives_a_tie_half_a_win_and_a_model_that_never_wins_a_rate_of_0():
    even = arena_hard.battles(pd.DataFrame({"model": "m", "game": [1, 2, 1], "verdict": ["A>B", "A>B", "A=B"]}))
    assert arena_hard.model_win_rate(even) == pytest.approx(50, abs=1e-6)
    lost = arena_hard.battles(pd.DataFrame({"model": "m", "game": [1, 2], "verdict": ["A>B", "B>>A"]}))
    assert arena_hard.mle_elo(lost)["m"] == -math.inf and arena_hard.model_win_rate(lost) == 0
    assert arena_hard.leaderboard(lost).loc[0, "win_rate"] == 0
    assert math.isnan(arena_hard.model_win_rate(arena_hard.battles(pd.DataFrame(columns=["model", "game", "verdict"]))))


ROUTE = {"allow_fallbacks": False, "require_parameters": True, "data_collection": "deny", "zdr": True}


@pytest.mark.parametrize("name", [name for name in config.JUDGES if config.API[name] is openrouter])
def test_each_arena_hard_judge_sends_temperature_0_and_4096_tokens_and_nothing_else(name):
    sent = openrouter.request_body(config.ARENA_HARD_JUDGES[name], [{"role": "user", "content": "u"}])
    pin = config.JUDGES[name]
    assert sent == {
        "model": pin["model"],
        "messages": [{"role": "user", "content": "u"}],
        "max_tokens": 4096,
        "temperature": 0,
        "provider": {"only": [pin["endpoint"]], **ROUTE, "max_price": pin["max_price"]},
        "plugins": [{"id": "context-compression", "enabled": False}],
        "usage": {"include": True},
        **pin["options"],
    }


@pytest.mark.parametrize("name", [name for name in config.JUDGES if config.API[name] is openai_api])
def test_each_arena_hard_judge_on_openai_s_api_sends_temperature_0_and_4096_tokens_and_its_tier(name):
    sent = openai_api.request_body(config.ARENA_HARD_JUDGES[name], [{"role": "user", "content": "u"}])
    pin = config.JUDGES[name]
    assert sent == {
        "model": pin["model"],
        "messages": [{"role": "user", "content": "u"}],
        "max_completion_tokens": 4096,
        "temperature": 0,
        "service_tier": pin["service_tier"],
        **pin["options"],
    }
