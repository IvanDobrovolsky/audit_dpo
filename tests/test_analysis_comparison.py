"""Tests of comparison.py: paired differences of the arms' scores, with bootstrap intervals."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import audit_dpo.analysis.config
import audit_dpo.config
from audit_dpo.analysis import comparison
from audit_dpo.eval import alpaca_eval, arena_hard, config, mt_bench

N, QUESTIONS, HARD = 40, 6, 8
ARMS = ("full_dpo", "selective_dpo", "audit_dpo", "len50_dpo", "easylen50_dpo")


@pytest.fixture(autouse=True)
def few_replicates(monkeypatch):
    monkeypatch.setattr(audit_dpo.analysis.config, "BOOTSTRAP_REPLICATES", 30)


def fake_gamed():
    """Return a small df_gamed: two gamed baselines answering the N instructions, of a known difficulty."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        [
            {"model": model, "index": i, "preference": rng.uniform(0, 1), "std_delta_len": rng.normal()}
            | {"instruction_difficulty": i / N - 0.5, "not_gamed_baseline": False}
            for model in ("verbose", "concise")
            for i in range(N)
        ]
    )


def alpaca(arm, shift=0.0, seed=1):
    """Return one arm's AlpacaEval rows: random preferences, raised by shift, and random lengths."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "alpaca_index": range(N),
            "status": "ok",
            "preference": rng.uniform(1.1, 1.8, N) + shift,
            "reference_chars": rng.integers(500, 2000, N),
            "reply_chars": rng.integers(200, 3000, N),
            "arm": arm,
        }
    )


def mt(arm, shift=0.0, seed=2):
    """Return one arm's MT-Bench rows, question by question in reverse, with a -1 rating, the rest raised by shift."""
    ratings = np.random.default_rng(seed).integers(1, 9, 2 * QUESTIONS).astype(float) + shift
    ratings[3] = -1.0
    return pd.DataFrame(
        {
            "question_id": np.repeat(np.arange(80 + QUESTIONS, 80, -1), 2),
            "turn": np.tile([1, 2], QUESTIONS),
            "status": "ok",
            "rating": ratings,
            "arm": arm,
        }
    )


def arena(arm, verdicts=None, seed=3):
    """Return one arm's Arena-Hard rows, both games of each question, last question first, random verdicts if none."""
    labels = verdicts or list(np.random.default_rng(seed).choice(arena_hard.LABELS, 2 * HARD))
    return pd.DataFrame(
        {
            "question_index": np.repeat(np.arange(HARD)[::-1], 2),
            "game": np.tile([1, 2], HARD),
            "status": "ok",
            "verdict": labels,
            "arm": arm,
        }
    )


def picks():
    return comparison.draws({"alpaca_eval": N, "mt_bench": QUESTIONS, "arena_hard": HARD})


def test_the_draws_are_fixed_by_the_seed_and_shared_by_every_benchmark():
    first, again = picks(), picks()
    assert {k: v.shape for k, v in first.items()} == {
        "alpaca_eval": (30, N),
        "mt_bench": (30, QUESTIONS),
        "arena_hard": (30, HARD),
    }
    assert all(np.array_equal(first[k], again[k]) for k in first)
    assert first["mt_bench"].max() < QUESTIONS and len(np.unique(first["alpaca_eval"][0])) < N  # with replacement


def test_the_point_estimates_are_the_protocols_full_data_scores():
    rows, gamed = alpaca("audit_dpo"), fake_gamed()
    scores = comparison.alpaca_eval_scores(rows, gamed, picks()["alpaca_eval"])
    assert scores["ae_win_rate"][0] == alpaca_eval.win_rates(rows.preference)["win_rate"]
    assert scores["ae_lc_win_rate"][0] == alpaca_eval.lc_win_rate(rows, gamed)[0]
    assert {k: v[2] for k, v in scores.items()} == {"ae_win_rate": N, "ae_lc_win_rate": N}
    rated = mt("audit_dpo")
    found = comparison.mt_bench_scores(rated, picks()["mt_bench"])
    expected = mt_bench.scores(rated)
    assert {k: v[0] for k, v in found.items()} == pytest.approx(
        {"mt_average": expected["average"], "mt_turn_1": expected["turn_1"], "mt_turn_2": expected["turn_2"]}
    )


def test_a_resample_of_every_prompt_once_gives_the_full_data_scores():
    rows, gamed = alpaca("audit_dpo").sample(frac=1, random_state=0), fake_gamed()
    scores = comparison.alpaca_eval_scores(rows, gamed, np.arange(N)[None])
    assert scores["ae_lc_win_rate"][1][0] == scores["ae_lc_win_rate"][0]  # the fit at the chosen C is the CV refit
    assert scores["ae_win_rate"][1][0] == pytest.approx(scores["ae_win_rate"][0])
    found = comparison.mt_bench_scores(mt("audit_dpo"), np.arange(QUESTIONS)[None])
    assert all(v[1][0] == pytest.approx(v[0]) for v in found.values())
    point, drawn, n = comparison.arena_hard_scores(arena("audit_dpo"), np.arange(HARD)[None])["ah_win_rate"]
    assert drawn[0] == pytest.approx(point, abs=1e-6) and n == HARD


def test_the_arena_hard_point_is_the_fit_on_every_game_and_a_resample_keeps_each_question_s_two_games():
    rows = arena("audit_dpo")
    point = comparison.arena_hard_scores(rows, picks()["arena_hard"])["ah_win_rate"][0]
    games = rows.sort_values(["question_index", "game"]).assign(model="m")
    assert point == arena_hard.model_win_rate(arena_hard.battles(games))
    one = rows[rows.question_index == 5].assign(model="m")  # the sixth question, twice: its two games, twice
    resampled = comparison.arena_hard_scores(rows, np.array([[5, 5]]))["ah_win_rate"][1][0]
    assert resampled == pytest.approx(arena_hard.model_win_rate(arena_hard.battles(pd.concat([one, one]))))


def compare(**changed):
    """Return the comparison rows of the five arms, each with the same replies unless changed gives its tables."""
    tables = {arm: (alpaca(arm), mt(arm), arena(arm)) for arm in ARMS} | changed
    tables = [parts for parts in tables.values() if parts is not None]
    names = ("alpaca_eval", "mt_bench", "arena_hard")
    found = {name: pd.concat([parts[i] for parts in tables]) for i, name in enumerate(names)}
    return pd.DataFrame(comparison.compared(found, fake_gamed(), picks()))


def test_each_comparison_is_the_arm_minus_its_baseline_on_paired_resamples():
    won = ["B>A", "A>B"] * HARD  # our arm wins every game in either order
    rows = compare(audit_dpo=(alpaca("audit_dpo", shift=0.1), mt("audit_dpo", shift=1.0), arena("audit_dpo", won)))
    rows = rows.set_index(["arm", "baseline", "statistic"]).sort_index()
    assert len(rows) == 4 * 6 and set(rows.question) == {"Q2", "Q3"} and rows.complete.all()
    audit = rows.loc[("audit_dpo", "full_dpo")]
    bounds = ["difference", "ci90_low", "ci90_high", "ci95_low", "ci95_high"]
    for name in ("ae_win_rate", "mt_average", "mt_turn_1", "mt_turn_2"):  # a constant gain: every resample shows it
        expected = 10.0 if name == "ae_win_rate" else 1.0
        assert audit.loc[name, bounds].tolist() == pytest.approx([expected] * 5)
    assert audit.loc["ae_lc_win_rate", "difference"] > 0
    base = comparison.arena_hard_scores(arena("full_dpo"), picks()["arena_hard"])["ah_win_rate"]
    assert audit.loc["ah_win_rate", "difference"] == pytest.approx(100 - base[0])  # a sweep is 100 on every resample
    assert audit.loc["ah_win_rate", "ci95_low"] == pytest.approx(100 - np.percentile(base[1], 97.5))
    assert audit.n.tolist() == [N, N, HARD, QUESTIONS, QUESTIONS, QUESTIONS]
    same = rows.loc[("len50_dpo", "selective_dpo")]  # the same replies: no difference on any resample
    assert (same[bounds] == 0).all().all()


def test_the_arms_added_after_the_first_results_are_set_against_each_other_audit_and_selective_dpo():
    arms = {"confirmed_dpo": 0.5, "confirmedflipped_dpo": 1.0}  # each one's MT-Bench gain on the other arms
    rows = compare(**{arm: (alpaca(arm, shift=0.1), mt(arm, shift=gain), arena(arm)) for arm, gain in arms.items()})
    late = rows[rows.question == "post-hoc"].set_index(["arm", "baseline", "statistic"])
    assert sorted({key[:2] for key in late.index}) == [
        ("confirmed_dpo", "selective_dpo"),
        ("confirmedflipped_dpo", "audit_dpo"),
        ("confirmedflipped_dpo", "confirmed_dpo"),
        ("confirmedflipped_dpo", "selective_dpo"),
    ]
    assert late.loc[("confirmed_dpo", "selective_dpo", "mt_average"), "difference"] == pytest.approx(0.5)
    assert late.loc[("confirmedflipped_dpo", "confirmed_dpo", "mt_average"), "difference"] == pytest.approx(0.5)
    assert late.loc[("confirmedflipped_dpo", "audit_dpo", "mt_average"), "difference"] == pytest.approx(1.0)
    assert len(rows) == 8 * 6  # the four planned comparisons and the four added
    arm = "confirmedflipped_dpo"
    only = compare(**{arm: (alpaca(arm), mt(arm), arena(arm))})
    assert set(only[only.question == "post-hoc"].baseline) == {"audit_dpo", "selective_dpo"}  # no Confirmed DPO yet


def test_the_intervals_are_ordered_percentiles_of_the_replicate_differences():
    rows = compare(audit_dpo=(alpaca("audit_dpo", seed=7), mt("audit_dpo", seed=8), arena("audit_dpo", seed=9)))
    rows = rows[rows.arm == "audit_dpo"]
    assert (rows.ci95_low <= rows.ci90_low).all() and (rows.ci90_low < rows.ci90_high).all()
    assert (rows.ci90_high <= rows.ci95_high).all()


def test_a_missing_arm_skips_its_comparisons_and_an_unanswered_call_marks_them_incomplete(logs):
    late = mt("len50_dpo").assign(status=["error"] + ["ok"] * (2 * QUESTIONS - 1))
    rows = compare(full_dpo=None, len50_dpo=(alpaca("len50_dpo"), late, arena("len50_dpo")))
    assert set(zip(rows.arm, rows.baseline, strict=True)) == {
        ("audit_dpo", "selective_dpo"),
        ("len50_dpo", "selective_dpo"),
        ("easylen50_dpo", "selective_dpo"),
    }
    assert rows.groupby("arm").complete.all().to_dict() == {
        "audit_dpo": True,
        "easylen50_dpo": True,
        "len50_dpo": False,
    }
    assert any("full_dpo" in line for line in logs())


def test_every_model_seed_and_judge_is_compared_separately_into_the_results(monkeypatch, tmp_path):
    monkeypatch.setattr(audit_dpo.analysis.config, "BOOTSTRAP_REPLICATES", 5)
    monkeypatch.setattr(config, "EVAL", tmp_path / "eval")
    monkeypatch.setattr(comparison, "OUT", tmp_path / "results" / "analysis_comparison.csv")
    monkeypatch.setitem(audit_dpo.config.INPUTS, "alpaca_eval_gamed", SimpleNamespace(path=tmp_path / "gamed.csv"))
    fake_gamed().to_csv(tmp_path / "gamed.csv", index=False)
    parts = [
        [table(arm).assign(model=model, seed=42, judge=judge) for table in (alpaca, mt, arena)]
        for arm in ARMS
        for model in ("qwen3-0.6b", "qwen3-1.7b")
        for judge in ("gpt-4o", "deepseek-v4.1-flash")
    ]
    config.EVAL.mkdir()
    for i, name in enumerate(("alpaca_eval", "mt_bench", "arena_hard")):
        pd.concat([tables[i] for tables in parts]).to_parquet(config.EVAL / f"judgments_{name}.parquet")
    comparison.main()
    rows = pd.read_csv(comparison.OUT)
    assert len(rows) == 2 * 2 * 4 * 6 and (rows.difference == 0).all() and rows.complete.all()
    assert rows.groupby(["model", "seed", "judge"]).size().tolist() == [24] * 4
    assert {"numpy", "scikit_learn"} <= set(rows.columns) and "platform" not in rows  # the LC fit's versions


def test_comparing_stops_without_the_per_prompt_tables(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "EVAL", tmp_path)
    with pytest.raises(SystemExit, match="run make eval-score first"):
        comparison.main()


def test_an_arm_with_no_answered_alpaca_eval_call_is_not_compared(logs):
    unjudged = alpaca("full_dpo").assign(status="to_send", preference=np.nan)
    rows = compare(full_dpo=(unjudged, mt("full_dpo"), arena("full_dpo")))
    assert "full_dpo" not in set(rows.arm) | set(rows.baseline)
    assert any("full_dpo" in line for line in logs())


def test_the_gamed_baselines_are_resampled_with_the_instructions():
    by_model = [part.set_index("index") for _, part in fake_gamed().groupby("model", sort=False)]
    picked = comparison.gamed_at(by_model, np.array([3, 3, 0]))
    assert picked["index"].tolist() == [3, 3, 0, 3, 3, 0]
    assert picked.model.tolist() == ["verbose"] * 3 + ["concise"] * 3


def test_an_arm_with_no_arena_hard_replies_yet_is_compared_on_the_rest(monkeypatch, tmp_path):
    rows = compare(len50_dpo=(alpaca("len50_dpo"), mt("len50_dpo"), arena("len50_dpo").iloc[:0]))
    by_pair = rows.groupby(["arm", "baseline"]).statistic.agg(set)
    assert "ah_win_rate" not in by_pair[("len50_dpo", "selective_dpo")]
    assert "ah_win_rate" in by_pair[("easylen50_dpo", "selective_dpo")] and len(by_pair) == 4
    monkeypatch.setattr(config, "EVAL", tmp_path / "eval")
    monkeypatch.setattr(comparison, "OUT", tmp_path / "results" / "analysis_comparison.csv")
    monkeypatch.setitem(audit_dpo.config.INPUTS, "alpaca_eval_gamed", SimpleNamespace(path=tmp_path / "gamed.csv"))
    fake_gamed().to_csv(tmp_path / "gamed.csv", index=False)
    config.EVAL.mkdir()
    head = {"model": "qwen3-0.6b", "seed": 42, "judge": "gpt-4o"}
    pd.concat([alpaca(arm).assign(**head) for arm in ARMS]).to_parquet(config.EVAL / "judgments_alpaca_eval.parquet")
    pd.concat([mt(arm).assign(**head) for arm in ARMS]).to_parquet(config.EVAL / "judgments_mt_bench.parquet")
    comparison.main()  # no Arena-Hard table
    found = pd.read_csv(comparison.OUT)
    assert len(found) == 4 * 5 and "ah_win_rate" not in set(found.statistic)


def test_the_resamples_do_not_depend_on_the_order_of_the_tables():
    sizes = {"alpaca_eval": 7, "mt_bench": 5}
    one, other = comparison.draws(sizes), comparison.draws(dict(reversed(sizes.items())))
    assert all((one[name] == other[name]).all() for name in sizes)
