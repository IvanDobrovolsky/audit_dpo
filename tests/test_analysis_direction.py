"""Tests of direction.py: each pair's differences side by side and their signs compared, in the comparison's order."""

import math

import pandas as pd
import pytest

import audit_dpo.config
from audit_dpo.analysis import comparison, config, direction

DS = "deepseek-v4.1-flash"
EXPECTED = """\
model,seed,judge,arm,baseline,lc,lc_ci95_low,lc_ci95_high,mt,mt_ci95_low,mt_ci95_high,ah,ah_ci95_low,ah_ci95_high,\
lc_as_mt,ah_as_lc,ah_as_mt,complete
qwen3-1.7b,42,gpt-4o,audit_dpo,full_dpo,2.5,1.5,3.5,0.0,-1.0,1.0,-3.0,-4.0,-2.0,zero,opposite,zero,False
qwen3-1.7b,42,gpt-4o,confirmedflipped_dpo,audit_dpo,0.5,-0.5,1.5,-0.1,-1.1,0.9,,,,opposite,not run,not run,True
qwen3-1.7b,42,deepseek-v4.1-flash,audit_dpo,full_dpo,-0.5,-1.5,0.5,-0.25,-1.25,0.75,,,,same,not run,not run,True
"""


@pytest.mark.parametrize(
    ("difference", "other", "label"),
    [
        (1.5, 0.2, "same"),
        (-1.5, -0.2, "same"),
        (1.5, -0.2, "opposite"),
        (-1.5, 0.2, "opposite"),
        (0.0, 0.2, "zero"),
        (-0.3, 0.0, "zero"),
        (math.nan, 0.2, "not run"),
        (0.0, math.nan, "not run"),  # a missing difference before a zero one
    ],
)
def test_two_differences_have_the_same_sign_opposite_ones_a_zero_or_one_not_run(difference, other, label):
    assert direction.sign_as(difference, other) == label


def test_the_pairs_are_next_steps_1_s_six_and_each_is_one_the_comparisons_measure():
    assert config.DIRECTION_PAIRS == (
        ("audit_dpo", "full_dpo"),
        ("audit_dpo", "selective_dpo"),
        ("confirmed_dpo", "selective_dpo"),
        ("confirmedflipped_dpo", "selective_dpo"),
        ("confirmedflipped_dpo", "confirmed_dpo"),
        ("confirmedflipped_dpo", "audit_dpo"),
    )
    assert set(config.DIRECTION_PAIRS) <= {pair for pairs in config.COMPARISONS.values() for pair in pairs}


def row(
    judge: str, arm: str, baseline: str, statistic: str, difference: float, complete: bool = True
) -> dict[str, str | int | float | bool]:
    """Return one comparison row of Qwen3-1.7B at seed 42, its 95% interval a point either side of the difference."""
    keys = {"model": "qwen3-1.7b", "seed": 42, "judge": judge, "arm": arm, "baseline": baseline, "statistic": statistic}
    interval = {"ci95_low": difference - 1, "ci95_high": difference + 1}
    return keys | {"difference": difference} | interval | {"complete": complete}


DIFFERENCES = [
    row("gpt-4o", "confirmedflipped_dpo", "audit_dpo", "ae_lc_win_rate", 0.5),
    row("gpt-4o", "confirmedflipped_dpo", "audit_dpo", "mt_average", -0.1),
    row("gpt-4o", "audit_dpo", "full_dpo", "ae_win_rate", 9.0),  # not read
    row("gpt-4o", "audit_dpo", "full_dpo", "ae_lc_win_rate", 2.5),
    row("gpt-4o", "audit_dpo", "full_dpo", "mt_average", 0.0),
    row("gpt-4o", "audit_dpo", "full_dpo", "ah_win_rate", -3.0, complete=False),
    row("gpt-4o", "confirmed_dpo", "selective_dpo", "mt_average", 0.2),  # no LC difference: no row
    row("gpt-4o", "len50_dpo", "selective_dpo", "ae_lc_win_rate", -4.5),  # not a pair of Next steps 1
    row(DS, "audit_dpo", "full_dpo", "ae_lc_win_rate", -0.5),
    row(DS, "audit_dpo", "full_dpo", "mt_average", -0.25),
]


def test_each_pair_with_an_lc_difference_gets_a_row_in_the_comparison_s_run_order_and_the_pairs_order(
    monkeypatch, tmp_path, logs
):
    monkeypatch.setattr(audit_dpo.config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(comparison, "OUT", tmp_path / "comparison.csv")
    monkeypatch.setattr(direction, "OUT", tmp_path / "direction.csv")
    pd.DataFrame(DIFFERENCES).to_csv(comparison.OUT, index=False)
    direction.main()
    assert direction.OUT.read_bytes() == EXPECTED.encode("utf-8")  # Arena-Hard's cells empty where it was not run
    assert logs() == ["wrote direction.csv"]
    found = direction.direction(pd.read_csv(comparison.OUT))
    assert found.loc[0, ["ah", "ah_ci95_low", "ah_ci95_high"]].tolist() == [-3.0, -4.0, -2.0]
    assert found.complete.tolist() == [False, True, True]  # Arena-Hard's row of the first one was not complete
