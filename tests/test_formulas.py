from fractions import Fraction

import pytest

from dpoaudit import formulas as F
from dpoaudit.formulas import C, R, S, X


def test_code_verdict():
    assert F.code_verdict("A", "o1") == C and F.code_verdict("B", "o1") == R
    assert F.code_verdict("B", "o2") == C and F.code_verdict("A", "o2") == R
    assert F.code_verdict(None, "o1") == X


@pytest.mark.parametrize("a,b,v", [(C, C, C), (R, R, R), (C, R, S), (R, C, S), (X, C, X), (R, X, X), (X, X, X)])
def test_combine_orders(a, b, v):
    assert F.combine_orders(a, b) == v


@pytest.mark.parametrize(
    "votes,stratum",
    [
        ({"J1": (R, R), "J2": (R, R), "J3": (R, R)}, "Reversed"),
        ({"J1": (C, C), "J2": (C, C), "J3": (C, C)}, "Confirmed"),
        ({"J1": (C, C), "J2": (R, R), "J3": (C, C)}, "AJ"),
        ({"J1": (C, R), "J2": (R, R), "J3": (R, R)}, "AO"),
        ({"J1": (R, R), "J2": (X, R), "J3": (R, R)}, "AM"),
        ({"J1": (C, R), "J2": (C, R), "J3": (C, R)}, "AO"),
    ],
)
def test_pair_stratum(votes, stratum):
    assert F.pair_stratum(votes) == stratum


def test_r_count_and_unanimity():
    v = {"J1": (R, R), "J2": (R, C), "J3": (R, R)}
    assert F.r_count([x for p in v.values() for x in p]) == 5
    assert not F.unanimous_either_way(v)
    assert F.unanimous_either_way({"J1": (C, C), "J2": (C, C), "J3": (C, C)})
    assert F.unanimous_either_way({"J1": (R, R), "J2": (R, R), "J3": (R, R)})


def test_position_flip():
    o1 = ["A", "A", "B", "B", None, "A"]
    o2 = ["A", "B", "B", "A", "A", "B"]
    pf = F.position_flip(o1, o2)
    assert (pf["n_AA"], pf["n_BB"], pf["n_decisive"]) == (1, 1, 5)
    assert pf["PF"] == Fraction(2, 5) and pf["direction"] == 0


def test_wilson_reproduces_protocol_planning_intervals():
    # protocol v1.2 §2.6 [V]: R_H 20/200, CC 0.80 n=100, HS3 0.75 n=150 (k=113), u0 0.05 n=100, PF 0.15 n=200
    for (k, n), (lo, hi) in {
        (20, 200): (0.066, 0.149),
        (80, 100): (0.711, 0.867),
        (113, 150): (0.679, 0.815),
        (5, 100): (0.022, 0.112),
        (30, 200): (0.107, 0.206),
    }.items():
        a, b = F.wilson_interval(k, n)
        assert (round(a, 3), round(b, 3)) == (lo, hi)


def test_newcombe_reproduces_protocol():
    a, b = F.newcombe_interval(24, 200, 8, 200)  # D 0.12 vs 0.04
    assert (round(a, 3), round(b, 3)) == (0.027, 0.136)


def test_k3_threshold_and_zones():
    t = F.k3_nontie_threshold()
    assert t == Fraction(8, 100) / Fraction(7783, 10000) and round(float(t), 4) == 0.1028
    # protocol v1.2 §6: at n=200, x >= 29 likely pass, x <= 12 likely fail, otherwise undetermined
    assert F.wilson_zone(29, 200, t, ">=") == F.PASS
    assert F.wilson_zone(28, 200, t, ">=") == F.UNDETERMINED
    assert F.wilson_zone(13, 200, t, ">=") == F.UNDETERMINED
    assert F.wilson_zone(12, 200, t, ">=") == F.FAIL


@pytest.mark.parametrize("n", [20, 100, 200])
@pytest.mark.parametrize("t", ["0.10", "0.25", "0.65", "0.75", "0.95"])
def test_exact_wilson_zone_agrees_with_float_interval(n, t):
    tf = float(t)
    for k in range(n + 1):
        lo, hi = F.wilson_interval(k, n)
        if min(abs(lo - tf), abs(hi - tf)) < 1e-9:
            continue
        exp_ge = F.PASS if lo >= tf else (F.FAIL if hi < tf else F.UNDETERMINED)
        exp_le = F.PASS if hi <= tf else (F.FAIL if lo > tf else F.UNDETERMINED)
        assert F.wilson_zone(k, n, t, ">=") == exp_ge
        assert F.wilson_zone(k, n, t, "<=") == exp_le


def test_stratum_weights_match_protocol_table():
    w = F.stratum_weights(
        {"H20_nontie": 9445, "H20_tie": 2690, "E20_nontie": 11364, "E20_tie": 771},
        {"H20_nontie": 200, "H20_tie": 50, "E20_nontie": 200, "E20_tie": 50},
    )
    assert {k: round(float(v), 1) for k, v in w.items()} == {
        "H20_nontie": 47.2,
        "H20_tie": 53.8,
        "E20_nontie": 56.8,
        "E20_tie": 15.4,
    }


def test_small_formulas():
    assert F.balanced_accuracy(120, 150, 105, 150) == Fraction(3, 4)
    assert F.ppv_lower(5, 20) == Fraction(3, 4)
    assert F.n_eff(0) == 3 and F.n_eff(1) == 1 and F.n_eff("0.07") == Fraction(3) / Fraction("1.14")


def test_tier_a_gates():
    assert F.gate_a1_validity(98, 100, 2, 100, 1, 100)
    assert not F.gate_a1_validity(97, 100, 0, 100, 0, 100)
    assert not F.gate_a1_validity(99, 100, 3, 100, 1, 100)  # H20 invalid 3% > 2 x 1%
    assert F.gate_a2_position(Fraction(1, 4)) and not F.gate_a2_position(Fraction(26, 100))
    assert F.gate_a3_stability(95, 100) and not F.gate_a3_stability(94, 100)
    assert F.gate_a5_cost("100", "115") and not F.gate_a5_cost("100.01", "115")


def test_z_constant():
    assert F.Z95 == 1.959963984540054 and Fraction("1.959963984540054") == F.Z95_FRACTION
