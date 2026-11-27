"""Reliability statistics against published worked examples and hand computations."""

import numpy as np
import pytest

from experiment_01_judge_panel import reliability


def test_wilson_and_newcombe_intervals_match_newcombe_1998():
    # Newcombe (1998), Stat Med 17:857-872, Table I: 81/263 -> 0.2553 to 0.3662; 15/148 -> 0.0624 to 0.1605
    assert reliability.wilson_interval(81, 263) == pytest.approx((0.2553, 0.3662), abs=5e-5)
    assert reliability.wilson_interval(15, 148) == pytest.approx((0.0624, 0.1605), abs=5e-5)
    assert reliability.wilson_interval(0, 10)[0] == 0.0 and reliability.wilson_interval(10, 10)[1] == 1.0
    assert reliability.wilson_proportion(0, 0) == {"k": 0, "n": 0, "p": None, "lo": None, "hi": None}
    # Newcombe (1998), Stat Med 17:873-890, example (a): 56/70 - 48/80, method 10 -> 0.0524 to 0.3339
    d = reliability.newcombe_difference(56, 70, 48, 80)
    assert d["diff"] == pytest.approx(0.2) and (d["lo"], d["hi"]) == pytest.approx((0.0524, 0.3339), abs=5e-5)
    assert reliability.newcombe_difference(1, 0, 1, 2)["diff"] is None


def test_share_counts_hits_only_among_the_selected_entries():
    s = reliability.share([True, True, False, True], [True, False, True, True])
    assert (s["k"], s["n"]) == (2, 3) and s == reliability.wilson_proportion(2, 3)


def test_fleiss_kappa_worked_example_and_complete_units():
    # Wikipedia "Fleiss' kappa" worked example: 10 subjects, 14 raters, 5 categories, kappa = 0.210
    counts = np.array(
        [
            [0, 0, 0, 0, 14],
            [0, 2, 6, 4, 2],
            [0, 0, 3, 5, 6],
            [0, 3, 9, 2, 0],
            [2, 2, 8, 1, 1],
            [7, 7, 0, 0, 0],
            [3, 2, 6, 3, 0],
            [2, 5, 3, 2, 2],
            [6, 5, 2, 1, 0],
            [0, 2, 2, 3, 7],
        ]
    )
    k = reliability.fleiss_kappa(counts)
    assert k["value"] == pytest.approx(0.210, abs=5e-4)
    assert k["observed"] == pytest.approx(0.378, abs=5e-4) and k["expected"] == pytest.approx(0.213, abs=5e-4)
    assert reliability.fleiss_kappa(np.array([[2, 0], [2, 0]]))["value"] is None  # one category only
    # kappa is computed on the units every rater labelled
    s = reliability.agreement_summary(
        reliability.count_matrix([("C", "C", "C"), ("C", "R", None), ("R", "R", "R")], ["C", "R"])
    )
    assert s["n_units"] == 3 and s["fleiss_kappa"]["n_units"] == 2 and s["fleiss_kappa"]["value"] == pytest.approx(1.0)


def test_krippendorff_alpha_worked_example_with_missing_data():
    # Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability", nominal example: 4 observers x 12 units
    # with missing data, alpha = 0.743
    obs = [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
        [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],
    ]
    a = reliability.krippendorff_alpha_nominal(reliability.count_matrix(list(zip(*obs, strict=True)), [1, 2, 3, 4, 5]))
    assert a["value"] == pytest.approx(0.743, abs=5e-4)
    assert a["n_units"] == 11  # unit 12 has one value and is not pairable
    assert reliability.krippendorff_alpha_nominal(np.array([[1, 0]]))["value"] is None


def test_gwet_ac1_by_hand_with_missing_data():
    # units (C,C,C), (C,C,R), (R,R,-), (C,-,-)
    # p_a over units with >= 2 raters: (1 + 1/3 + 1) / 3 = 7/9
    # pi_C over units with >= 1 rater: (1 + 2/3 + 0 + 1) / 4 = 2/3; p_e = 2 * (2/3)(1/3) / (2 - 1) = 4/9
    # AC1 = (7/9 - 4/9) / (1 - 4/9) = 3/5
    counts = reliability.count_matrix(
        [("C", "C", "C"), ("C", "C", "R"), ("R", "R", None), ("C", None, None)], ["C", "R"]
    )
    g = reliability.gwet_ac1(counts)
    assert g["value"] == pytest.approx(0.6) and g["observed"] == pytest.approx(7 / 9) and g["n_units"] == 3


def test_cohen_kappa_worked_example():
    # Wikipedia "Cohen's kappa" worked example: yes/yes 20, yes/no 5, no/yes 10, no/no 15 -> kappa = 0.4
    x = ["yes"] * 25 + ["no"] * 25
    y = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    k = reliability.cohen_kappa(x, y, ["yes", "no"])
    assert k["value"] == pytest.approx(0.4) and k["observed"] == pytest.approx(0.7) and k["expected"] == 0.5
    assert reliability.cohen_kappa(["C", "C", None], ["C", "R", "R"], ["C", "R"])["n_units"] == 2
    assert reliability.cohen_kappa(["C"], ["C"], ["C", "R"])["value"] is None  # p_e = 1


def test_bootstrap_is_seeded_and_brackets_the_estimate():
    rows = [("C", "C", "C")] * 30 + [("R", "R", "R")] * 20 + [("C", "R", "C")] * 10
    counts = reliability.count_matrix(rows, ["C", "R"])
    boot = reliability.bootstrap_summary(counts, 200, seed=7)
    assert boot == reliability.bootstrap_summary(counts, 200, seed=7)
    alpha = reliability.krippendorff_alpha_nominal(counts)["value"]
    assert boot["krippendorff_alpha"]["lo"] < alpha < boot["krippendorff_alpha"]["hi"]
    assert boot["fleiss_kappa"]["replicates"] == 200
    assert reliability.bootstrap_summary(counts[:0], 10, seed=7)["gwet_ac1"] == {
        "lo": None,
        "hi": None,
        "replicates": 0,
    }
