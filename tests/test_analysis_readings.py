"""Tests of the readings: every branch of step 6's two rules at their bounds, in the one run the rule is fixed for."""

import pandas as pd
import pytest

import audit_dpo.config
from audit_dpo.analysis import comparison, config, readings
from audit_dpo.eval import score

AUDIT, SELECTIVE = 18.651703, 20.418765  # GPT-4o's LC of Audit and Selective DPO, the rule's thresholds


@pytest.mark.parametrize(
    ("difference", "ci95_high", "reading"),
    [
        (-0.5, -0.1, "the Confirmed pairs hurt"),
        (-0.5, 0.0, "lower, within the interval"),  # that upper end at 0 or above
        (-0.5, 1.0, "lower, within the interval"),
        (0.0, 2.0, "no sign that the Confirmed pairs hurt"),  # 0 or above
        (1.504709, 3.598537, "no sign that the Confirmed pairs hurt"),
    ],
)
def test_confirmed_dpo_is_read_from_its_lc_minus_selective_dpo_s_and_the_upper_end_of_its_interval(
    difference, ci95_high, reading
):
    assert readings.confirmed(difference, ci95_high) == reading


@pytest.mark.parametrize(
    ("lc", "ci95_low", "reading"),
    [
        (18.0, 0.5, "no gain on Audit DPO"),
        (AUDIT, 0.5, "no gain on Audit DPO"),  # 18.651703 or less
        (19.142975, -3.3, "gains on Audit DPO, trails Selective DPO"),
        (SELECTIVE, 0.5, "gains on Audit DPO, trails Selective DPO"),  # up to 20.418765
        (21.0, -0.5, "ahead of Selective DPO, within the interval"),
        (21.0, 0.0, "ahead of Selective DPO, within the interval"),  # that lower end at 0 or below
        (21.0, 0.1, "beats Selective DPO"),
    ],
)
def test_confirmed_flipped_dpo_is_read_from_its_lc_then_the_lower_end_of_its_interval_against_selective_dpo(
    lc, ci95_low, reading
):
    assert readings.confirmed_flipped(lc, AUDIT, SELECTIVE, ci95_low) == reading


def benchmark_rows(model: str, seed: int, judge: str, shift: float) -> list[dict[str, str | int | float]]:
    """Return one run and judge's LC rows: Selective and Audit DPO and the two post-hoc methods."""
    scores = {"selective_dpo": SELECTIVE, "audit_dpo": AUDIT, "confirmed_dpo": 19.0, "confirmedflipped_dpo": 21.0}
    return [
        {"model": model, "arm": arm, "seed": seed, "judge": judge, "ae_lc_win_rate": lc + shift}
        for arm, lc in scores.items()
    ]


def difference_rows(model: str, seed: int, judge: str, shift: float) -> list[dict[str, str | int | float]]:
    """Return one run and judge's post-hoc LC differences, and an MT-Bench row the rule does not read."""
    pairs = {("confirmed_dpo", "selective_dpo"): (-1.42, -3.0), ("confirmedflipped_dpo", "selective_dpo"): (0.58, 0.2)}
    rows = [
        {"model": model, "seed": seed, "judge": judge, "arm": arm, "baseline": baseline}
        | {"statistic": "ae_lc_win_rate", "difference": d + shift, "ci95_low": low + shift, "ci95_high": 2 + shift}
        for (arm, baseline), (d, low) in pairs.items()
    ]
    return [*rows, rows[0] | {"statistic": "mt_average", "difference": 5.0, "ci95_high": -1.0}]


def write_results(tmp_path, monkeypatch, runs: list[dict], differences: list[dict]) -> None:
    """Point the scores, differences and readings at tmp_path and write the first two there."""
    monkeypatch.setattr(audit_dpo.config, "REPO_ROOT", tmp_path)
    for module, name in ((score, "runs.csv"), (comparison, "differences.csv"), (readings, "readings.csv")):
        monkeypatch.setattr(module, "OUT", tmp_path / name)
    pd.DataFrame(runs).to_csv(score.OUT, index=False)
    pd.DataFrame(differences).to_csv(comparison.OUT, index=False)


def test_the_readings_are_of_the_rule_s_one_run_and_judge_and_other_post_hoc_runs_get_none(monkeypatch, tmp_path, logs):
    assert config.READING_RUN == ("qwen3-1.7b", 42, "gpt-4o")
    assert config.READING_THRESHOLDS == {"audit_dpo": AUDIT, "selective_dpo": SELECTIVE}
    unread = [("qwen3-0.6b", 42, "gpt-4o"), ("qwen3-1.7b", 43, "gpt-4o"), ("qwen3-1.7b", 42, "deepseek-v4.1-flash")]
    runs = [row for run in unread for row in benchmark_rows(*run, -5)] + benchmark_rows(*config.READING_RUN, 0)
    differences = [row for run in unread for row in difference_rows(*run, -5)]
    write_results(tmp_path, monkeypatch, runs, differences + difference_rows(*config.READING_RUN, 0))
    readings.main()
    found = pd.read_csv(readings.OUT, keep_default_na=False)
    assert found.to_dict("records") == [
        {"model": "qwen3-1.7b", "seed": 42, "judge": "gpt-4o", "method": "confirmed_dpo"}
        | {"baseline": "selective_dpo", "value": -1.42, "reading": "lower, within the interval"},
        {"model": "qwen3-1.7b", "seed": 42, "judge": "gpt-4o", "method": "confirmedflipped_dpo"}
        | {"baseline": "", "value": 21.0, "reading": "beats Selective DPO"},
    ]
    unread_runs = [{"model": "qwen3-0.6b", "seed": 42}, {"model": "qwen3-1.7b", "seed": 43}]  # not the other judge's
    assert logs()[0] == f"no reading for the post-hoc runs of {unread_runs}: no rule is fixed for them"


def test_the_readings_stop_if_the_rule_s_run_no_longer_has_the_fixed_thresholds(monkeypatch, tmp_path):
    runs = benchmark_rows(*config.READING_RUN, 0)
    runs[1]["ae_lc_win_rate"] = 18.0  # Audit DPO's LC, rescored
    write_results(tmp_path, monkeypatch, runs, difference_rows(*config.READING_RUN, 0))
    with pytest.raises(SystemExit, match=r"fixed \{'audit_dpo': 18.651703.*LC win rates are \{'audit_dpo': 18.0,"):
        readings.main()
