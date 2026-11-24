"""Active sampling of H50 pairs and prediction-powered estimates of the share whose authors prefer UF-rejected."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TypedDict

import numpy as np

from audit_dpo import sampling

Z95 = 1.959963984540054


class Estimate(TypedDict):
    """The estimate at one coefficient l (``coef``), its 95% interval and the width a uniform sample would give."""

    coef: float
    theta: float
    se: float
    lo: float
    hi: float
    width: float
    uniform_width: float


class Report(TypedDict):
    """The estimates at l = 0 (authors only), l = 1 (PPI) and l* (PPI++) for one target population."""

    n_pop: int
    n_labelled: int
    mean_f: float
    l_0: Estimate
    l_1: Estimate
    l_star: Estimate


def hash_uniform(hex_digest: str) -> float:
    """Return a SHA-256 hex digest read as a number in [0, 1)."""
    return int(hex_digest, 16) / 2**256


def hash_uniforms(keys: Sequence[str], purpose: str, seed: str | None = None) -> np.ndarray:
    """Return each key's ``sampling.h`` hash under ``purpose`` read as a number in [0, 1)."""
    return np.array([hash_uniform(sampling.h(purpose, k, seed)) for k in keys], dtype=np.float64)


def poisson_sizes(f: np.ndarray, floor: float) -> np.ndarray:
    """Return the sizes floor + (1 - floor) * s / mean(s), with s = sqrt(f (1 - f)); all 1 when every s is 0."""
    s = np.sqrt(f * (1 - f))
    mean = float(s.mean())
    return floor + (1 - floor) * (s / mean if mean > 0 else np.ones_like(s))


def poisson_draw(u: np.ndarray, lam: np.ndarray, n: int) -> np.ndarray:
    """Return the indices of the n units with the smallest u / lambda (sequential Poisson sampling)."""
    return np.argsort(u / lam, kind="stable")[:n]


def active_inclusion(lam: np.ndarray, n: int, frame_sum: float | None = None) -> np.ndarray:
    """Return min(1, n lambda / frame_sum), a sequential Poisson draw's inclusion probabilities; default sum(lambda)."""
    return np.minimum(1.0, n * lam / (lam.sum() if frame_sum is None else frame_sum))


def combined_inclusion(pi_f: np.ndarray, pi_a: np.ndarray) -> np.ndarray:
    """Return the probability of being drawn by either of two independent draws."""
    return 1 - (1 - pi_f) * (1 - pi_a)


def theta_hat(coef: float, mean_f: float, f: np.ndarray, y: np.ndarray, pi: np.ndarray, n_pop: int) -> float:
    """Return l * mean_f + (1 / N) * sum((y - l f) / pi) over the labelled units, with l = ``coef``."""
    return coef * mean_f + float(np.sum((y - coef * f) / pi)) / n_pop


def poisson_variance(coef: float, f: np.ndarray, y: np.ndarray, pi: np.ndarray, n_pop: int) -> float:
    """Return the Poisson-sampling variance estimate (1 / N^2) * sum((1 - pi) (y - l f)^2 / pi^2)."""
    return float(np.sum((1 - pi) * (y - coef * f) ** 2 / pi**2)) / n_pop**2


def optimal_l(f: np.ndarray, y: np.ndarray, pi: np.ndarray) -> float:
    """Return the l that minimises the estimated variance, sum(w f y) / sum(w f^2) with w = (1 - pi) / pi^2."""
    w = (1 - pi) / pi**2
    den = float(np.sum(w * f * f))
    return float(np.sum(w * f * y)) / den if den > 0 else 0.0


def uniform_variance(coef: float, f: np.ndarray, y: np.ndarray, pi: np.ndarray, n_pop: int) -> float:
    """Return the variance a uniform sample of the same size would give at l, from the weighted labelled residuals."""
    n = len(y)
    r, w = y - coef * f, 1 / pi
    mean = float(np.sum(w * r) / np.sum(w))
    s2 = float(np.sum(w * (r - mean) ** 2) / np.sum(w))
    return max(0.0, 1 - n / n_pop) * s2 / n


def ppi_estimate(coef: float, f_pop: np.ndarray, f: np.ndarray, y: np.ndarray, pi: np.ndarray) -> Estimate:
    """Return the estimate at l = ``coef`` with its 95% interval and the uniform-sample width."""
    n_pop = len(f_pop)
    theta = theta_hat(coef, float(f_pop.mean()), f, y, pi, n_pop)
    se = math.sqrt(poisson_variance(coef, f, y, pi, n_pop))
    uniform_se = math.sqrt(uniform_variance(coef, f, y, pi, n_pop))
    return {
        "coef": float(coef),
        "theta": theta,
        "se": se,
        "lo": theta - Z95 * se,
        "hi": theta + Z95 * se,
        "width": 2 * Z95 * se,
        "uniform_width": 2 * Z95 * uniform_se,
    }


def ppi_report(f_pop: np.ndarray, f: np.ndarray, y: np.ndarray, pi: np.ndarray) -> Report:
    """Return the estimates at l = 0, 1 and l* of the population mean of y.

    Args:
        f_pop: The census share f of every unit of the target population.
        f: f of the labelled units of the population.
        y: The labels of those units, 1 or 0.
        pi: Their inclusion probabilities under the design.

    Raises:
        ValueError: If no unit is labelled, the arrays differ in length, or an inclusion probability is outside (0, 1].
    """
    f_pop, f, y, pi = (np.asarray(a, dtype=np.float64) for a in (f_pop, f, y, pi))
    if len(y) == 0 or not len(f) == len(y) == len(pi):
        raise ValueError("need at least one labelled unit, with one f, y and pi each")
    if not ((pi > 0) & (pi <= 1)).all():
        raise ValueError("inclusion probabilities must be in (0, 1]")
    return {
        "n_pop": len(f_pop),
        "n_labelled": len(y),
        "mean_f": float(f_pop.mean()),
        "l_0": ppi_estimate(0.0, f_pop, f, y, pi),
        "l_1": ppi_estimate(1.0, f_pop, f, y, pi),
        "l_star": ppi_estimate(optimal_l(f, y, pi), f_pop, f, y, pi),
    }
