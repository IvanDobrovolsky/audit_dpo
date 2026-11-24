import numpy as np
import pytest

import active_ppi as ap
import config
from audit_dpo import sampling

N_POP, N_F, N_A, REPS = 4000, 50, 50, 2000  # Part F never runs short here, so Part A keeps its 50


def population(rng):
    """Return a synthetic H50: census shares f, author labels y and a tie flag."""
    kind = rng.random(N_POP)
    f = np.where(kind < 0.15, 1.0, np.where(kind < 0.6, 0.0, rng.integers(1, 6, N_POP) / 6))
    y = (rng.random(N_POP) < 0.05 + 0.85 * f).astype(float)
    return f, y, rng.random(N_POP) < 0.2


def test_hash_uniforms_read_the_sampling_hash():
    keys = [f"uf:{i}" for i in range(200)]
    u = ap.hash_uniforms(keys, "audit-active")
    assert u[0] == int(sampling.h("audit-active", keys[0]), 16) / 2**256
    assert ((u >= 0) & (u < 1)).all() and len(set(u)) == len(u)
    assert (ap.hash_uniforms(keys, "audit-active") == u).all() and (ap.hash_uniforms(keys, "other") != u).all()


def test_sizes_draw_and_inclusion():
    f = np.array([0.0, 1.0, 0.5, 0.5, 1 / 6, 0.0])
    lam = ap.poisson_sizes(f, 0.5)
    s = np.sqrt(f * (1 - f))
    assert lam == pytest.approx(0.5 + 0.5 * s / s.mean())
    assert lam[0] == lam[1] == 0.5 and lam[2] == lam.max()
    assert (ap.poisson_sizes(np.array([0.0, 1.0]), 0.5) == 1).all()  # no split pair: a uniform draw
    u = np.array([0.9, 0.1, 0.4, 0.3, 0.2, 0.05])
    assert list(ap.poisson_draw(u, lam, 3)) == list(np.argsort(u / lam)[:3])
    pi = ap.active_inclusion(lam, 2)
    assert pi == pytest.approx(np.minimum(1, 2 * lam / lam.sum()))
    assert ap.active_inclusion(lam, 100).max() == 1
    frame = lam[1:].sum()  # a draw from every unit but the first
    assert ap.active_inclusion(lam, 2, frame) == pytest.approx(np.minimum(1, 2 * lam / frame))
    assert ap.combined_inclusion(np.array([0.5, 0.0]), np.array([0.5, 0.2])) == pytest.approx([0.75, 0.2])


def test_estimates_match_the_formulas():
    f_pop = np.array([1.0, 0.0, 0.5, 0.5, 1.0, 0.0, 0.25, 0.75])
    f, y, pi = f_pop[[0, 2, 5]], np.array([1.0, 0.0, 1.0]), np.array([0.5, 0.25, 0.1])
    n = len(f_pop)
    r = ap.ppi_report(f_pop, f, y, pi)
    for name, coef in (("l_0", 0.0), ("l_1", 1.0)):
        e = r[name]
        assert e["theta"] == pytest.approx(coef * f_pop.mean() + np.sum((y - coef * f) / pi) / n)
        v = np.sum((1 - pi) * (y - coef * f) ** 2 / pi**2) / n**2
        assert e["se"] == pytest.approx(np.sqrt(v)) and e["hi"] - e["lo"] == pytest.approx(e["width"])
    w = (1 - pi) / pi**2
    assert r["l_star"]["coef"] == pytest.approx(np.sum(w * f * y) / np.sum(w * f * f))
    assert r["n_pop"] == 8 and r["n_labelled"] == 3
    # every pair labelled with certainty: no sampling error
    exact = ap.ppi_report(f_pop, f_pop, f_pop, np.ones(n))
    assert exact["l_0"]["theta"] == pytest.approx(f_pop.mean()) and exact["l_0"]["se"] == 0
    with pytest.raises(ValueError):
        ap.ppi_report(f_pop, f, y, np.array([0.5, 0.0, 0.1]))
    with pytest.raises(ValueError):
        ap.ppi_report(f_pop, f[:0], y[:0], pi[:0])


def simulate():
    """Return the population and, per replicate, the estimates for all pairs and for the non-tie domain.

    Each replicate draws as draw_audit does: Part F uniformly from the f = 1 pairs, then Part A by sequential Poisson
    sampling from the pairs outside Part F.
    """
    rng = np.random.default_rng(20261124)
    f, y, tie = population(rng)
    reversed_ = np.flatnonzero(f == 1)
    pi_f = np.where(f == 1, N_F / len(reversed_), 0.0)
    lam = ap.poisson_sizes(f, config.ACTIVE_FLOOR)
    pi = ap.combined_inclusion(pi_f, ap.active_inclusion(lam, N_A, lam.sum() - N_F * lam[reversed_[0]]))
    hits, runs = np.zeros(N_POP), []
    for _ in range(REPS):
        part_f = rng.choice(reversed_, N_F, replace=False)
        outside_f = np.setdiff1d(np.arange(N_POP), part_f)
        lab = np.concatenate([part_f, outside_f[ap.poisson_draw(rng.random(len(outside_f)), lam[outside_f], N_A)]])
        hits[lab] += 1
        dom = lab[~tie[lab]]
        runs.append((ap.ppi_report(f, f[lab], y[lab], pi[lab]), ap.ppi_report(f[~tie], f[dom], y[dom], pi[dom])))
    return f, y, tie, hits / REPS, pi, runs


@pytest.fixture(scope="module")
def simulation():
    return simulate()


def test_inclusion_probabilities_match_the_draw(simulation):
    f, _, _, empirical, pi, _ = simulation
    for group in (f == 0, f == 1, (f > 0) & (f < 1)):
        assert empirical[group].mean() == pytest.approx(pi[group].mean(), rel=0.03)


def test_estimates_are_unbiased_and_cover(simulation):
    _, y, tie, _, _, runs = simulation
    for d, truth in ((0, y.mean()), (1, y[~tie].mean())):
        for name in ("l_0", "l_1", "l_star"):
            est = [r[d][name] for r in runs]
            theta = np.array([e["theta"] for e in est])
            mc_se = theta.std() / np.sqrt(REPS)
            if name != "l_star":  # l* is fitted on the same labels, so only nearly unbiased
                assert abs(theta.mean() - truth) < 4 * mc_se, (d, name)
            # the Poisson-sampling formula overstates a fixed-size draw's variance unless the residuals are centred
            mean_v = np.mean([e["se"] ** 2 for e in est])
            assert 0.85 * theta.var() <= mean_v <= 1.7 * theta.var(), (d, name)
            if name == "l_1":
                assert mean_v == pytest.approx(theta.var(), rel=0.1), d
            coverage = np.mean([e["lo"] <= truth <= e["hi"] for e in est])
            assert 0.92 <= coverage <= 0.99, (d, name, coverage)


def test_prediction_narrows_the_interval(simulation):
    *_, runs = simulation
    for name in ("l_1", "l_star"):
        assert np.mean([r[0][name]["width"] for r in runs]) < np.mean([r[0]["l_0"]["width"] for r in runs])
    assert all(r[0]["l_1"]["uniform_width"] > 0 for r in runs)
