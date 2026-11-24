"""Inter-rater agreement statistics and confidence intervals for proportions."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Sequence
from typing import TypedDict

import numpy as np

Z95 = 1.959963984540054


class Proportion(TypedDict):
    """A proportion k / n with its Wilson 95% interval; p, lo and hi are None when n = 0."""

    k: int
    n: int
    p: float | None
    lo: float | None
    hi: float | None


class Difference(TypedDict):
    """A difference of two proportions with its 95% interval; all None when a sample is empty."""

    diff: float | None
    lo: float | None
    hi: float | None


class PairedDifference(Difference):
    """A paired difference with the exact McNemar p-value and its 2 x 2 table."""

    mcnemar_exact_p: float | None
    table: dict[str, int]


class ChanceCorrected(TypedDict):
    """A chance-corrected agreement statistic with its observed and chance agreement."""

    value: float | None
    observed: float | None
    expected: float | None
    n_units: int


class FleissKappa(ChanceCorrected):
    """Fleiss' kappa with the number of raters per unit."""

    n_raters: int | None


class KrippendorffAlpha(TypedDict):
    """Krippendorff's alpha with its observed and expected disagreement."""

    value: float | None
    observed_disagreement: float | None
    expected_disagreement: float | None
    n_units: int
    n_values: int


class AgreementSummary(TypedDict):
    """Fleiss' kappa, Krippendorff's alpha and Gwet's AC1 on one count matrix."""

    fleiss_kappa: FleissKappa
    krippendorff_alpha: KrippendorffAlpha
    gwet_ac1: ChanceCorrected
    n_units: int
    n_complete_units: int


class BootstrapInterval(TypedDict):
    """A percentile 95% interval; lo and hi are None when no replicate is defined."""

    lo: float | None
    hi: float | None
    replicates: int


def wilson_interval(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Return the Wilson score interval (lower, upper) for the proportion k / n.

    Raises:
        ValueError: If ``n`` is not positive or ``k`` is outside [0, n].
    """
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k={k}, n={n}")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if k == 0 else max(0.0, centre - half)  # exactly 0 and 1 at the edges, free of rounding error
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


def wilson(k: int, n: int) -> Proportion:
    """Return k / n with its Wilson 95% interval."""
    if n == 0:
        return {"k": int(k), "n": 0, "p": None, "lo": None, "hi": None}
    lo, hi = wilson_interval(int(k), int(n))
    return {"k": int(k), "n": int(n), "p": k / n, "lo": lo, "hi": hi}


def newcombe_interval(k1: int, n1: int, k2: int, n2: int, z: float = Z95) -> tuple[float, float]:
    """Return Newcombe's hybrid score interval for p1 - p2 of two independent samples (Newcombe 1998, method 10)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_interval(k1, n1, z)
    l2, u2 = wilson_interval(k2, n2, z)
    d = p1 - p2
    return d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def difference(k1: int, n1: int, k2: int, n2: int) -> Difference:
    """Return p1 - p2 with Newcombe's 95% interval."""
    if n1 == 0 or n2 == 0:
        return {"diff": None, "lo": None, "hi": None}
    lo, hi = newcombe_interval(int(k1), int(n1), int(k2), int(n2))
    return {"diff": k1 / n1 - k2 / n2, "lo": lo, "hi": hi}


def paired_difference(both: int, first_only: int, second_only: int, neither: int, z: float = Z95) -> PairedDifference:
    """Return p1 - p2 on the same units, with Newcombe's paired interval (method 10) and the exact McNemar test.

    The arguments are the 2 x 2 table: units that succeed under both measurements, the first only, the second only
    or neither.
    """
    table = {"both": int(both), "first_only": int(first_only), "second_only": int(second_only), "neither": int(neither)}
    n = both + first_only + second_only + neither
    if n == 0:
        return {"diff": None, "lo": None, "hi": None, "mcnemar_exact_p": None, "table": table}
    k1, k2 = both + first_only, both + second_only
    p1, p2 = k1 / n, k2 / n
    l1, u1 = wilson_interval(k1, n, z)
    l2, u2 = wilson_interval(k2, n, z)
    margins = (both + first_only) * (second_only + neither) * (both + second_only) * (first_only + neither)
    phi = 0.0 if margins == 0 else (both * neither - first_only * second_only) / math.sqrt(margins)
    d = p1 - p2
    delta = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    eps = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return {
        "diff": d,
        "lo": d - delta,
        "hi": d + eps,
        "mcnemar_exact_p": mcnemar_exact(first_only, second_only),
        "table": table,
    }


def mcnemar_exact(first_only: int, second_only: int) -> float:
    """Return the two-sided exact McNemar p-value of the two discordant counts."""
    m = first_only + second_only
    if m == 0:
        return 1.0
    k = min(first_only, second_only)
    tail = sum(math.comb(m, i) for i in range(k + 1)) / 2**m
    return min(1.0, 2 * tail)


def count_matrix(ratings: Iterable[Sequence[Hashable]], categories: Sequence[Hashable]) -> np.ndarray:
    """Return the units x categories count matrix from one row of rater values per unit.

    A value not in ``categories``, such as None, is missing.
    """
    index = {c: j for j, c in enumerate(categories)}
    rows = []
    for unit in ratings:
        row = [0] * len(categories)
        for v in unit:
            j = index.get(v)
            if j is not None:
                row[j] += 1
        rows.append(row)
    return np.array(rows, dtype=np.int64).reshape(-1, len(categories))


def _counts(counts: np.ndarray) -> np.ndarray:
    a = np.asarray(counts, dtype=np.float64)
    if a.ndim != 2 or (a < 0).any():
        raise ValueError("counts must be a 2-D array of non-negative counts")
    return a


def fleiss_kappa(counts: np.ndarray) -> FleissKappa:
    """Return Fleiss' kappa for units that all have the same number of raters.

    Returns:
        The statistic; ``value`` is None when there are no units or every answer is in one category.

    Raises:
        ValueError: If rows have different totals or fewer than two raters.
    """
    a = _counts(counts)
    if len(a) == 0:
        return {"value": None, "observed": None, "expected": None, "n_units": 0, "n_raters": None}
    totals = a.sum(axis=1)
    n = totals[0]
    if (totals != n).any() or n < 2:
        raise ValueError("Fleiss' kappa needs the same number (>= 2) of raters on every unit")
    p_i = ((a * a).sum(axis=1) - n) / (n * (n - 1))
    p_bar = float(p_i.mean())
    p_j = a.sum(axis=0) / (len(a) * n)
    p_e = float((p_j * p_j).sum())
    value = None if math.isclose(p_e, 1.0) else (p_bar - p_e) / (1 - p_e)
    return {"value": value, "observed": p_bar, "expected": p_e, "n_units": int(len(a)), "n_raters": int(n)}


def krippendorff_alpha_nominal(counts: np.ndarray) -> KrippendorffAlpha:
    """Return Krippendorff's alpha for nominal values, dropping units with fewer than two values.

    Returns:
        The statistic; ``value`` is None when no unit is pairable or only one category occurs.
    """
    a = _counts(counts)
    m = a.sum(axis=1)
    a, m = a[m >= 2], m[m >= 2]
    if len(a) == 0:
        return {
            "value": None,
            "observed_disagreement": None,
            "expected_disagreement": None,
            "n_units": 0,
            "n_values": 0,
        }
    w = 1.0 / (m - 1)
    o = np.einsum("u,uc,uk->ck", w, a, a) - np.diag((w[:, None] * a).sum(axis=0))
    n_c = o.sum(axis=1)
    n = float(n_c.sum())
    off_o = float(o.sum() - np.trace(o))
    off_e = float(n * n - (n_c * n_c).sum())
    d_o = off_o / n
    d_e = off_e / (n * (n - 1))
    value = None if off_e == 0 else 1.0 - (n - 1) * off_o / off_e
    return {
        "value": value,
        "observed_disagreement": d_o,
        "expected_disagreement": d_e,
        "n_units": int(len(a)),
        "n_values": int(round(n)),
    }


def gwet_ac1(counts: np.ndarray) -> ChanceCorrected:
    """Return Gwet's AC1 for any number of raters, allowing missing data.

    Args:
        counts: Units x categories, with a column for every possible category, used or not.

    Returns:
        The statistic; ``value`` is None when no unit has two raters.

    Raises:
        ValueError: If there are fewer than two categories.
    """
    a = _counts(counts)
    q = a.shape[1]
    if q < 2:
        raise ValueError("Gwet's AC1 needs at least two categories")
    r = a.sum(axis=1)
    rated = a[r >= 1]
    pairable = a[r >= 2]
    if len(pairable) == 0:
        return {"value": None, "observed": None, "expected": None, "n_units": 0}
    rp = pairable.sum(axis=1)
    p_a = float(((pairable * (pairable - 1)).sum(axis=1) / (rp * (rp - 1))).mean())
    pi = (rated / rated.sum(axis=1, keepdims=True)).mean(axis=0)
    p_e = float((pi * (1 - pi)).sum() / (q - 1))
    value = None if math.isclose(p_e, 1.0) else (p_a - p_e) / (1 - p_e)
    return {"value": value, "observed": p_a, "expected": p_e, "n_units": int(len(pairable))}


def cohen_kappa(x: Sequence[Hashable], y: Sequence[Hashable], categories: Sequence[Hashable]) -> ChanceCorrected:
    """Return Cohen's kappa for two raters on the units where both gave a value in ``categories``.

    Returns:
        The statistic; ``value`` is None when no unit has both values or chance agreement is 1.
    """
    cats = list(categories)
    pairs = [(a, b) for a, b in zip(x, y, strict=True) if a in cats and b in cats]
    n = len(pairs)
    if n == 0:
        return {"value": None, "observed": None, "expected": None, "n_units": 0}
    p_o = sum(a == b for a, b in pairs) / n
    p_e = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    value = None if math.isclose(p_e, 1.0) else (p_o - p_e) / (1 - p_e)
    return {"value": value, "observed": p_o, "expected": p_e, "n_units": n}


def agreement_summary(counts: np.ndarray) -> AgreementSummary:
    """Return Fleiss' kappa, Krippendorff's alpha and Gwet's AC1 on one count matrix.

    Fleiss' kappa uses only the complete units, those with the most raters.
    """
    a = np.asarray(counts)
    totals = a.sum(axis=1) if len(a) else np.zeros(0)
    full = int(totals.max()) if len(a) else 0
    complete = a[totals == full] if full >= 2 else a[:0]
    return {
        "fleiss_kappa": fleiss_kappa(complete),
        "krippendorff_alpha": krippendorff_alpha_nominal(a),
        "gwet_ac1": gwet_ac1(a),
        "n_units": int(len(a)),
        "n_complete_units": int(len(complete)),
    }


def bootstrap_summary(counts: np.ndarray, n_boot: int, seed: int) -> dict[str, BootstrapInterval]:
    """Return percentile 95% intervals of the ``agreement_summary`` statistics, resampling units.

    A replicate where a statistic is undefined is left out of that statistic's interval.
    """
    a = np.asarray(counts)
    rng = np.random.Generator(np.random.PCG64(seed))
    draws: dict[str, list[float]] = {"fleiss_kappa": [], "krippendorff_alpha": [], "gwet_ac1": []}
    for _ in range(n_boot if len(a) else 0):
        s = agreement_summary(a[rng.integers(0, len(a), len(a))])
        for name, values in draws.items():
            if s[name]["value"] is not None:
                values.append(s[name]["value"])
    out = {}
    for name, values in draws.items():
        if values:
            lo, hi = np.percentile(values, [2.5, 97.5])
            out[name] = {"lo": float(lo), "hi": float(hi), "replicates": len(values)}
        else:
            out[name] = {"lo": None, "hi": None, "replicates": 0}
    return out
