"""Agreement statistics against published worked examples and hand computations."""

import math

import numpy as np
import pytest

from audit_dpo import agreement as A


def test_wilson_and_newcombe_intervals_match_newcombe_1998():
    # Newcombe (1998), Stat Med 17:857-872, Table I: 81/263 -> 0.2553 to 0.3662; 15/148 -> 0.0624 to 0.1605
    assert A.wilson_interval(81, 263) == pytest.approx((0.2553, 0.3662), abs=5e-5)
    assert A.wilson_interval(15, 148) == pytest.approx((0.0624, 0.1605), abs=5e-5)
    assert A.wilson_interval(0, 10)[0] == 0.0 and A.wilson_interval(10, 10)[1] == 1.0
    assert A.wilson(0, 0)["p"] is None
    with pytest.raises(ValueError):
        A.wilson_interval(3, 2)
    # Newcombe (1998), Stat Med 17:873-890, example (a): 56/70 - 48/80, method 10 -> 0.0524 to 0.3339
    assert A.newcombe_interval(56, 70, 48, 80) == pytest.approx((0.0524, 0.3339), abs=5e-5)
    assert A.difference(56, 70, 48, 80)["diff"] == pytest.approx(0.2)
    assert A.difference(1, 0, 1, 2)["diff"] is None


def test_fleiss_kappa_worked_example():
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
    k = A.fleiss_kappa(counts)
    assert k["value"] == pytest.approx(0.210, abs=5e-4)
    assert k["observed"] == pytest.approx(0.378, abs=5e-4) and k["expected"] == pytest.approx(0.213, abs=5e-4)
    with pytest.raises(ValueError):
        A.fleiss_kappa(np.array([[2, 0], [1, 0]]))  # unequal raters per unit
    assert A.fleiss_kappa(np.array([[2, 0], [2, 0]]))["value"] is None  # one category only
    # the summary computes Fleiss on the units every rater labelled
    s = A.agreement_summary(A.count_matrix([("C", "C", "C"), ("C", "R", None), ("R", "R", "R")], ["C", "R"]))
    assert s["n_units"] == 3 and s["n_complete_units"] == 2 and s["fleiss_kappa"]["value"] == pytest.approx(1.0)


def test_krippendorff_alpha_worked_example_with_missing_data():
    # Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability", nominal example: 4 observers x 12 units
    # with missing data, alpha = 0.743
    obs = [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
        [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],
    ]
    counts = A.count_matrix(list(zip(*obs, strict=True)), [1, 2, 3, 4, 5])
    a = A.krippendorff_alpha_nominal(counts)
    assert a["value"] == pytest.approx(0.743, abs=5e-4)
    assert a["n_units"] == 11 and a["n_values"] == 40  # unit 12 has one value and is not pairable
    assert A.krippendorff_alpha_nominal(np.array([[1, 0]]))["value"] is None


def test_gwet_ac1_by_hand_with_missing_data():
    # units (C,C,C), (C,C,R), (R,R,-), (C,-,-)
    # p_a over units with >= 2 raters: (1 + 1/3 + 1) / 3 = 7/9
    # pi_C over units with >= 1 rater: (1 + 2/3 + 0 + 1) / 4 = 2/3; p_e = 2 * (2/3)(1/3) / (2 - 1) = 4/9
    # AC1 = (7/9 - 4/9) / (1 - 4/9) = 3/5
    counts = A.count_matrix([("C", "C", "C"), ("C", "C", "R"), ("R", "R", None), ("C", None, None)], ["C", "R"])
    g = A.gwet_ac1(counts)
    assert g["value"] == pytest.approx(0.6) and g["observed"] == pytest.approx(7 / 9) and g["n_units"] == 3


def test_paired_difference_by_hand():
    # table: both 10, first only 5, second only 1, neither 4 (n = 20): p1 = 15/20, p2 = 11/20, D = 0.2
    # phi = (10*4 - 5*1) / sqrt(15 * 5 * 11 * 9) = 35 / sqrt(7425)
    def wilson(k, n, z=A.Z95):
        p = k / n
        c = (p + z * z / (2 * n)) / (1 + z * z / n)
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return c - h, c + h

    (l1, u1), (l2, u2) = wilson(15, 20), wilson(11, 20)
    phi = 35 / math.sqrt(7425)
    p1, p2 = 0.75, 0.55
    lo = 0.2 - math.sqrt((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2)
    hi = 0.2 + math.sqrt((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2)
    d = A.paired_difference(10, 5, 1, 4)
    assert d["diff"] == pytest.approx(0.2) and (d["lo"], d["hi"]) == pytest.approx((lo, hi))
    # exact McNemar on 5 vs 1 discordant: 2 * P(X <= 1 | n = 6, 1/2) = 2 * 7/64
    assert d["mcnemar_exact_p"] == pytest.approx(14 / 64)
    assert A.paired_difference(0, 0, 0, 0)["diff"] is None
    # phi = 0 when a margin is empty, which leaves the independent interval
    d = A.paired_difference(6, 4, 0, 0)
    assert (d["lo"], d["hi"]) == pytest.approx(A.newcombe_interval(10, 10, 6, 10))


def test_cohen_kappa_worked_example():
    # Wikipedia "Cohen's kappa" worked example: yes/yes 20, yes/no 5, no/yes 10, no/no 15 -> kappa = 0.4
    x = ["yes"] * 25 + ["no"] * 25
    y = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    k = A.cohen_kappa(x, y, ["yes", "no"])
    assert k["value"] == pytest.approx(0.4) and k["observed"] == pytest.approx(0.7) and k["expected"] == 0.5
    assert A.cohen_kappa(["C", "C", None], ["C", "R", "R"], ["C", "R"])["n_units"] == 2
    assert A.cohen_kappa(["C"], ["C"], ["C", "R"])["value"] is None  # p_e = 1
