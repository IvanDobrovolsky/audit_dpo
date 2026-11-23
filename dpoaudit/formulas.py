"""Verdict coding, pair strata, intervals and gate arithmetic (protocol v1.2 §1, §2.2, §5, §6).

Gate decisions use exact rational arithmetic (``fractions.Fraction``) with
z = 1.959963984540054 taken from its decimal string. Interval end points are reported as floats.

Wilson zones avoid square roots: the Wilson interval is {x : n (p - x)^2 <= z^2 x (1 - x)}, so with
f(x) = n (p - x)^2 - z^2 x (1 - x) (convex, negative strictly inside the interval):
lower >= t  <=>  t <= p and f(t) >= 0;   upper <= t  <=>  t >= p and f(t) >= 0;
lower > t   <=>  t < p and f(t) > 0;     upper < t   <=>  t > p and f(t) > 0.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction

from . import constants

Z95_TEXT = "1.959963984540054"
Z95 = float(Z95_TEXT)
Z95_FRACTION = Fraction(Z95_TEXT)

C, R, X, S = "C", "R", "X", "S"
PASS, FAIL, UNDETERMINED = "pass", "fail", "undetermined"


def _frac(x) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(str(x))


# ---------------------------------------------------------------------------- verdict coding
def code_verdict(letter: str | None, order: str) -> str:
    """C if the judge prefers the reference, R if the other response, X if missing.

    o1 puts the reference in slot A; o2 puts it in slot B.
    """
    if letter is None:
        return X
    if order == "o1":
        return C if letter == "A" else R
    if order == "o2":
        return C if letter == "B" else R
    raise ValueError(order)


def combine_orders(v_o1: str, v_o2: str) -> str:
    """V_ij from the two orders: C (both C), R (both R), X (either X), S (order-inconsistent)."""
    if X in (v_o1, v_o2):
        return X
    if v_o1 == v_o2:
        return v_o1
    return S


def r_count(verdicts: Iterable[str]) -> int:
    """r_i: number of R among the six order-level verdicts."""
    return sum(1 for v in verdicts if v == R)


def pair_stratum(per_judge_orders: Mapping[str, tuple[str, str]]) -> str:
    """Classify one pair's six verdicts (three judges, two orders) into a panel stratum.

    AM (any X), Reversed (all six R), Confirmed (all six C), AJ (judges order-consistent but
    disagreeing), AO (the rest: some order-inconsistent judge, no X).
    """
    flat = [v for pair in per_judge_orders.values() for v in pair]
    if X in flat:
        return "AM"
    if all(v == R for v in flat):
        return "Reversed"
    if all(v == C for v in flat):
        return "Confirmed"
    v_ij = [combine_orders(*pair) for pair in per_judge_orders.values()]
    if S not in v_ij:
        return "AJ"
    return "AO"


def unanimous_either_way(per_judge_orders: Mapping[str, tuple[str, str]]) -> bool:
    """For TIE items (u0): all six verdicts pick the same response."""
    flat = [v for pair in per_judge_orders.values() for v in pair]
    return X not in flat and (all(v == C for v in flat) or all(v == R for v in flat))


# ---------------------------------------------------------------------------- per-judge metrics
def position_flip(letters_o1: Sequence[str | None], letters_o2: Sequence[str | None]) -> dict:
    """PF_j = (n_AA + n_BB) / n_decisive and direction (n_AA - n_BB) / (n_AA + n_BB).

    n_AA: items where the judge answered A in both orders (it followed slot A, not the content);
    n_decisive: items with a valid letter in both orders.
    """
    n_aa = n_bb = n_dec = 0
    for a, b in zip(letters_o1, letters_o2, strict=True):
        if a is None or b is None:
            continue
        n_dec += 1
        n_aa += a == "A" and b == "A"
        n_bb += a == "B" and b == "B"
    pf = Fraction(n_aa + n_bb, n_dec) if n_dec else None
    direction = Fraction(n_aa - n_bb, n_aa + n_bb) if (n_aa + n_bb) else None
    return {"n_AA": n_aa, "n_BB": n_bb, "n_decisive": n_dec, "PF": pf, "direction": direction}


def balanced_accuracy(correct_o1: int, n_o1: int, correct_o2: int, n_o2: int) -> Fraction:
    """B2: (acc^(1) + acc^(2)) / 2."""
    return (Fraction(correct_o1, n_o1) + Fraction(correct_o2, n_o2)) / 2


def ppv_lower(fu_h, r_h) -> Fraction:
    """B4: PPV_lower = 1 - FU_h / R_H."""
    return 1 - _frac(fu_h) / _frac(r_h)


def n_eff(rho_bar) -> Fraction:
    """Effective number of judges, 3 / (1 + 2 rho_bar)."""
    return Fraction(3) / (1 + 2 * _frac(rho_bar))


def stratum_weights(frame_n: Mapping[str, int], sample_n: Mapping[str, int]) -> dict[str, Fraction]:
    """Design weights N/n per stratum."""
    return {s: Fraction(frame_n[s], sample_n[s]) for s in frame_n}


def k3_nontie_threshold() -> Fraction:
    """K3: Reversed among all H20 >= 0.08  <=>  non-tie Reversed rate >= 0.08 / 0.7783."""
    k3 = constants.load()["k3"]
    return Fraction(k3["share_of_h20"]) / Fraction(k3["nontie_share_of_h20"])


# ---------------------------------------------------------------------------- intervals
def wilson_interval(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("n must be positive")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def _wilson_f(k: int, n: int, t: Fraction, z: Fraction) -> Fraction:
    p = Fraction(k, n)
    return n * (p - t) ** 2 - z * z * t * (1 - t)


def wilson_lower_ge(k: int, n: int, t, z: Fraction = Z95_FRACTION) -> bool:
    t = _frac(t)
    return t <= Fraction(k, n) and _wilson_f(k, n, t, z) >= 0


def wilson_upper_le(k: int, n: int, t, z: Fraction = Z95_FRACTION) -> bool:
    t = _frac(t)
    return t >= Fraction(k, n) and _wilson_f(k, n, t, z) >= 0


def wilson_lower_gt(k: int, n: int, t, z: Fraction = Z95_FRACTION) -> bool:
    t = _frac(t)
    return t < Fraction(k, n) and _wilson_f(k, n, t, z) > 0


def wilson_upper_lt(k: int, n: int, t, z: Fraction = Z95_FRACTION) -> bool:
    t = _frac(t)
    return t > Fraction(k, n) and _wilson_f(k, n, t, z) > 0


def wilson_zone(k: int, n: int, threshold, good: str) -> str:
    """Tier-B three-zone decision on the Wilson 95% CI.

    good='>=': pass if lower >= t, fail if upper < t. good='<=': pass if upper <= t, fail if lower > t.
    """
    if good == ">=":
        if wilson_lower_ge(k, n, threshold):
            return PASS
        if wilson_upper_lt(k, n, threshold):
            return FAIL
        return UNDETERMINED
    if good == "<=":
        if wilson_upper_le(k, n, threshold):
            return PASS
        if wilson_lower_gt(k, n, threshold):
            return FAIL
        return UNDETERMINED
    raise ValueError(good)


def newcombe_interval(k1: int, n1: int, k2: int, n2: int, z: float = Z95) -> tuple[float, float]:
    """Newcombe hybrid-score CI for p1 - p2 (method 10, Wilson limits of each arm)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_interval(k1, n1, z)
    l2, u2 = wilson_interval(k2, n2, z)
    d = p1 - p2
    return d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


# ---------------------------------------------------------------------------- Tier A point gates
def gate_a1_validity(valid: int, calls: int, inv_h20: int, n_h20: int, inv_e20: int, n_e20: int) -> bool:
    """A1: first-attempt valid >= 0.98 and H20 invalid rate <= 2 x E20 invalid rate."""
    return Fraction(valid, calls) >= Fraction(98, 100) and inv_h20 * n_e20 <= 2 * inv_e20 * n_h20


def gate_a2_position(pf: Fraction) -> bool:
    """A2: PF <= 0.25."""
    return pf <= Fraction(1, 4)


def gate_a3_stability(agree: int, n: int) -> bool:
    """A3: R1 per-verdict agreement >= 0.95."""
    return Fraction(agree, n) >= Fraction(95, 100)


def gate_a5_cost(upper_bound_usd, cap_usd) -> bool:
    """A5: 1.15 x full-panel upper bound <= approved cap."""
    return Fraction(115, 100) * _frac(upper_bound_usd) <= _frac(cap_usd)
