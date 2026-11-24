"""Part A's sequential Poisson draw and prediction-powered estimates of the share of H50 the authors reverse."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from audit_dpo import sampling
from audit_dpo.config import JSON
from experiment_01_judge_panel import config


def hash_uniforms(keys: Sequence[str], purpose: str) -> np.ndarray:
    """Return each key's ``sampling.hash_int`` under ``purpose`` read as a number in [0, 1)."""
    return np.array([sampling.hash_int(purpose, k) / 2**256 for k in keys], dtype=np.float64)


def poisson_sizes(f: np.ndarray, floor: float) -> np.ndarray:
    """Return the sizes floor + (1 - floor) * s / mean(s), with s = sqrt(f (1 - f)); all 1 when every s is 0."""
    s = np.sqrt(f * (1 - f))
    return floor + (1 - floor) * (s / s.mean() if s.mean() > 0 else np.ones_like(s))


def poisson_draw(u: np.ndarray, lam: np.ndarray, n: int, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a mask of the n ``frame`` units with the smallest u / lambda, and min(1, n lambda / sum over the frame)."""
    idx = np.flatnonzero(frame)
    drawn = np.zeros(len(u), dtype=bool)
    drawn[idx[np.argsort(u[idx] / lam[idx], kind="stable")[:n]]] = True
    return drawn, np.minimum(1.0, n * lam / lam[frame].sum())


def ppi_estimate(coef: float, f_pop: np.ndarray, f: np.ndarray, y: np.ndarray, pi: np.ndarray) -> dict[str, float]:
    """Return theta(l = coef) with its Poisson-sampling 95% interval and the width a uniform sample would give."""
    n_pop, r, w = len(f_pop), y - coef * f, 1 / pi
    theta = coef * float(f_pop.mean()) + float(np.sum(r * w)) / n_pop
    se = math.sqrt(float(np.sum((1 - pi) * (r * w) ** 2))) / n_pop
    # A uniform sample of the same size: the weighted variance of the residuals, with the finite-population factor.
    s2 = float(np.sum(w * (r - np.sum(w * r) / np.sum(w)) ** 2) / np.sum(w))
    uniform_se = math.sqrt(max(0.0, 1 - len(y) / n_pop) * s2 / len(y))
    return {
        "coef": float(coef),
        "theta": theta,
        "se": se,
        "lo": theta - config.Z95 * se,
        "hi": theta + config.Z95 * se,
        "width": 2 * config.Z95 * se,
        "uniform_width": 2 * config.Z95 * uniform_se,
    }


def ppi_report(f_pop: np.ndarray, f: np.ndarray, y: np.ndarray, pi: np.ndarray) -> dict[str, JSON]:
    """Return the estimates at l = 0, 1 and l* of the mean of y over ``f_pop``, from the labelled units' f, y and pi."""
    w = (1 - pi) / pi**2
    den = float(np.sum(w * f * f))
    l_star = float(np.sum(w * f * y)) / den if den > 0 else 0.0
    coefs = {"l_0": 0.0, "l_1": 1.0, "l_star": l_star}
    estimates = {name: ppi_estimate(coef, f_pop, f, y, pi) for name, coef in coefs.items()}
    return {"n_pop": len(f_pop), "n_labelled": len(y), "mean_f": float(f_pop.mean()), **estimates}
