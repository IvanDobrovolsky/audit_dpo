"""Inter-rater reliability: Fleiss' kappa, Krippendorff's alpha, Gwet's AC1, Cohen's kappa and bootstrap intervals."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence

import numpy as np
from numpy.typing import ArrayLike

Stat = dict[str, float | int | None]  # one statistic and its parts, as written to the results JSON
UNDEFINED: Stat = {"value": None, "observed": None, "expected": None, "n_units": 0}


def count_matrix(ratings: ArrayLike, categories: Sequence[Hashable]) -> np.ndarray:
    """Return the units x categories counts of a units x raters array; values outside ``categories`` are missing."""
    r = np.asarray(ratings, dtype=object)
    return np.stack([(r == c).sum(axis=1) for c in categories], axis=1)


def chance_corrected(observed: float, expected: float, n_units: int) -> Stat:
    """Return (observed - expected) / (1 - expected) with its parts; the value is None when expected is 1."""
    value = None if math.isclose(expected, 1.0) else (observed - expected) / (1 - expected)
    return {"value": value, "observed": observed, "expected": expected, "n_units": n_units}


def pair_agreement(counts: np.ndarray) -> np.ndarray:
    """Return each unit's number of agreeing ordered rater pairs, sum over categories of n (n - 1)."""
    return (counts * (counts - 1)).sum(axis=1)


def fleiss_kappa(counts: np.ndarray) -> Stat:
    """Return Fleiss' kappa on the units with the most raters (the complete units)."""
    r = counts.sum(axis=1)
    if len(counts) == 0 or r.max() < 2:
        return dict(UNDEFINED)
    a, n = counts[r == r.max()], r.max()
    p_j = a.sum(axis=0) / a.sum()
    return chance_corrected(float(pair_agreement(a).mean() / (n * (n - 1))), float((p_j * p_j).sum()), len(a))


def krippendorff_alpha_nominal(counts: np.ndarray) -> Stat:
    """Return Krippendorff's nominal alpha on the units with two or more values, with 1 - D_o and 1 - D_e."""
    m = counts.sum(axis=1)
    a, m = counts[m >= 2], m[m >= 2]
    if len(a) == 0:
        return dict(UNDEFINED)
    n_c = a.sum(axis=0)
    n = n_c.sum()
    observed = float((pair_agreement(a) / (m - 1)).sum() / n)
    return chance_corrected(observed, float((n_c * (n_c - 1)).sum() / (n * (n - 1))), len(a))


def gwet_ac1(counts: np.ndarray) -> Stat:
    """Return Gwet's AC1 with missing data; ``counts`` has a column for every category."""
    r = counts.sum(axis=1)
    pairable, rp = r >= 2, r[r >= 2]
    if len(rp) == 0:
        return dict(UNDEFINED)
    observed = float((pair_agreement(counts[pairable]) / (rp * (rp - 1))).mean())
    pi = (counts[r >= 1] / r[r >= 1, None]).mean(axis=0)
    return chance_corrected(observed, float((pi * (1 - pi)).sum() / (counts.shape[1] - 1)), len(rp))


def cohen_kappa(x: Sequence[Hashable], y: Sequence[Hashable], categories: Sequence[Hashable]) -> Stat:
    """Return Cohen's kappa for two raters on the units where both gave a value in ``categories``."""
    pairs = [(a, b) for a, b in zip(x, y, strict=True) if a in categories and b in categories]
    n = len(pairs)
    if n == 0:
        return dict(UNDEFINED)
    expected = sum(sum(a == c for a, _ in pairs) * sum(b == c for _, b in pairs) for c in categories) / n**2
    return chance_corrected(sum(a == b for a, b in pairs) / n, expected, n)


STATS = {"fleiss_kappa": fleiss_kappa, "krippendorff_alpha": krippendorff_alpha_nominal, "gwet_ac1": gwet_ac1}


def agreement_summary(counts: np.ndarray) -> dict[str, Stat | int]:
    """Return Fleiss' kappa, Krippendorff's alpha and Gwet's AC1 on one count matrix, and its number of units."""
    return {name: stat(counts) for name, stat in STATS.items()} | {"n_units": len(counts)}


def bootstrap_summary(counts: np.ndarray, n_boot: int, seed: int) -> dict[str, Stat]:
    """Return percentile 95% intervals of the three statistics over resampled units, leaving out undefined replicates."""
    rng = np.random.Generator(np.random.PCG64(seed))
    samples = [counts[rng.integers(0, len(counts), len(counts))] for _ in range(n_boot if len(counts) else 0)]
    out = {}
    for name, stat in STATS.items():
        values = [v for v in (stat(s)["value"] for s in samples) if v is not None]
        lo, hi = np.percentile(values, [2.5, 97.5]).tolist() if values else (None, None)
        out[name] = {"lo": lo, "hi": hi, "replicates": len(values)}
    return out
