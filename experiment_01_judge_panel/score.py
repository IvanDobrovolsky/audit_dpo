"""Score the panel run and the author audit: Q1, flips, agreement, the length baseline, precision and PPI estimates."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

import audit_dpo.config
from audit_dpo import results, sampling, ultrafeedback
from audit_dpo.config import JSON
from experiment_01_judge_panel import active_ppi, audit, config, panel, reliability
from experiment_01_judge_panel.panel import PREFERENCES, C, R, X

TIE_SUBSETS = {"all": (0, 1), "nontie": (0,), "ties": (1,)}
PANEL_CODING = (
    f"{panel.VERDICT_CODING}; three_judges: unit = pair x order, raters = judges; six_runs: unit = pair, raters = "
    "judge x order; kappa on units with all raters valid, alpha and AC1 on 2+ values"
)
AUDIT_CODING = f"{panel.VERDICT_CODING}; unit = one audit pair"
SUMMARY_FILE, PAIRS_FILE = "audit.json", "audit_pairs.csv"
PARTS = ("F", "A")


def wilson_interval(k: int, n: int) -> tuple[float, float]:
    """Return the Wilson score 95% interval for k / n, exactly 0 or 1 at the edges."""
    z = config.Z95
    p, den = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (0.0 if k == 0 else max(0.0, centre - half)), (1.0 if k == n else min(1.0, centre + half))


def wilson_proportion(k: int, n: int) -> reliability.Stat:
    """Return k, n, p = k / n and its Wilson 95% interval; p, lo and hi are None when n = 0."""
    lo, hi = wilson_interval(k, n) if n else (None, None)
    return {"k": k, "n": n, "p": k / n if n else None, "lo": lo, "hi": hi}


def share(hits: ArrayLike, among: ArrayLike | None = None) -> reliability.Stat:
    """Return the share of the ``among`` entries (default all) that are also ``hits``, as ``wilson_proportion``."""
    hits = np.asarray(hits, dtype=bool)
    among = np.ones_like(hits) if among is None else np.asarray(among, dtype=bool)
    return wilson_proportion(int((hits & among).sum()), int(among.sum()))


def newcombe_difference(k1: int, n1: int, k2: int, n2: int) -> reliability.Stat:
    """Return p1 - p2 of two independent samples with Newcombe's hybrid score 95% interval (method 10)."""
    if n1 == 0 or n2 == 0:
        return {"diff": None, "lo": None, "hi": None}
    p1, p2 = k1 / n1, k2 / n2
    (l1, u1), (l2, u2) = wilson_interval(k1, n1), wilson_interval(k2, n2)
    d = p1 - p2
    return {"diff": d, "lo": d - math.hypot(p1 - l1, u2 - p2), "hi": d + math.hypot(u1 - p1, p2 - l2)}


def judge_verdicts(pairs: pd.DataFrame, judge: str) -> np.ndarray:
    """Return one judge's verdict codes as a pairs x orders array."""
    return pairs[[f"v_{judge}_{o}" for o in config.ORDERS]].to_numpy()


def class_shares(p: pd.DataFrame) -> dict[str, JSON]:
    """Return each class's count and Wilson share, and bounds on the Reversed share over the Missing pairs."""
    n = len(p)
    out: dict[str, JSON] = {"pairs": n, **{cls: share(p.cls == cls) for cls in panel.CLASSES}}
    out["Contested or Missing"] = share(p.cls.isin([panel.CONTESTED, panel.MISSING]))
    # A Missing pair none of whose valid verdicts is C could still be Reversed.
    could = int(((p.cls == panel.MISSING) & (p[panel.VERDICT_COLUMNS] != C).all(axis=1)).sum())
    k = out[panel.REVERSED]["k"]
    lower, upper = (k / n, (k + could) / n) if n else (None, None)
    out["reversed_bounds"] = {"missing_could_be_reversed": could, "lower": lower, "upper": upper}
    return out


def reversal_difference(a: dict[str, JSON], b: dict[str, JSON]) -> dict[str, JSON]:
    """Return the Reversed share of ``a`` minus ``b`` with Newcombe's 95% interval and bounds over Missing pairs."""
    d: dict[str, JSON] = newcombe_difference(*(x[panel.REVERSED][q] for x in (a, b) for q in ("k", "n")))
    if d["diff"] is not None:
        ba, bb = a["reversed_bounds"], b["reversed_bounds"]
        d["bounds_for_missing"] = {"lower": ba["lower"] - bb["upper"], "upper": ba["upper"] - bb["lower"]}
    return d


def q1_table(pairs: pd.DataFrame) -> dict[str, JSON]:
    """Return the class shares per part over all pairs, non-tie pairs and ties, and H50 minus E20 reversals."""
    parts = {
        part: {s: class_shares(pairs[(pairs.part == part) & pairs.tie.isin(t)]) for s, t in TIE_SUBSETS.items()}
        for part in config.PANEL_PARTS
    }
    h50, e20 = parts[audit_dpo.config.H50], parts[audit_dpo.config.E20]
    diff = {s: reversal_difference(h50[s], e20[s]) for s in ("all", "nontie")}
    return {"parts": parts, f"reversed_{audit_dpo.config.H50}_minus_{audit_dpo.config.E20}": diff}


def judge_agreement(pairs: pd.DataFrame) -> dict[str, JSON]:
    """Return each judge's order consistency and slot-A share, pairwise agreement, and kappa, alpha and AC1."""
    v = {j: judge_verdicts(pairs, j) for j in config.JUDGES}
    per_judge: dict[str, JSON] = {}
    for j, (o1, o2) in ((j, x.T) for j, x in v.items()):
        # Slot A holds the UF-chosen answer in o1 and the UF-rejected answer in o2.
        slot_a, valid = np.concatenate([o1 == C, o2 == R]), np.concatenate([o1 != X, o2 != X])
        per_judge[j] = {"order_consistency": share(o1 == o2, (o1 != X) & (o2 != X)), "share_A": share(slot_a, valid)}
    between = {f"{a}~{b}": share(v[a] == v[b], (v[a] != X) & (v[b] != X)) for a, b in combinations(v, 2)}
    by_order = np.concatenate([pairs[[f"v_{j}_{o}" for j in config.JUDGES]].to_numpy() for o in config.ORDERS])
    six_runs = reliability.count_matrix(pairs[panel.VERDICT_COLUMNS].to_numpy(), PREFERENCES)
    return {
        "per_judge": per_judge,
        "pairwise_agreement": between,
        "three_judges": reliability.agreement_summary(reliability.count_matrix(by_order, PREFERENCES)),
        "six_runs": reliability.agreement_summary(six_runs),
    }


def length_baseline(pairs: pd.DataFrame) -> dict[str, JSON]:
    """Return, on pairs of unequal length, how often each class and each judge sides with the longer answer."""
    out: dict[str, JSON] = {}
    for name in ("all", "nontie"):
        p = pairs[pairs.tie.isin(TIE_SUBSETS[name]) & (pairs.lc != pairs.lr)]
        rej_longer, rev, conf = (p.lr > p.lc).to_numpy(), (p.cls == panel.REVERSED).to_numpy(), p.cls == panel.CONFIRMED
        longer = np.tile(np.where(rej_longer, R, C), len(config.ORDERS))
        by_judge = {j: judge_verdicts(p, j).T.ravel() for j in config.JUDGES}
        out[name] = {
            "pairs": len(p),
            "reversed_rejected_longer": share(rej_longer, rev),
            "base_rejected_longer": share(rej_longer),
            "confirmed_chosen_longer": share(~rej_longer, conf),
            "judge_backs_uf_label": {j: share(v == C, v != X) for j, v in by_judge.items()},
            "judge_picks_longer": {j: share(v == longer, v != X) for j, v in by_judge.items()},
        }
    return out


def final_code_counts(codes: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Return the number of jobs per judge, part and last code."""
    part = codes.item_key.map(dict(zip(items.item_key, items.part, strict=True))).rename("part")
    t = pd.crosstab([codes.judge, part], codes.code)
    return t.reindex(columns=list(panel.LAST_CODES), fill_value=0).reset_index()


def panel_results(panel_dir: Path, items: pd.DataFrame, results_dir: Path) -> tuple[pd.DataFrame, dict[Path, str]]:
    """Return the pair table and the panel's results files in ``results_dir``; raise ValueError if a job is open."""
    codes = panel.load_codes(panel_dir, items.item_key.tolist())
    if n_open := panel.open_jobs(codes):
        raise ValueError(f"the panel run in {panel_dir} has {n_open} open jobs: run panel.py again")
    pairs = panel.pair_table(items, codes)
    h50_reversed = (pairs.part == audit_dpo.config.H50) & (pairs.cls == panel.REVERSED)
    pairs["flip"] = (h50_reversed & (config.FLIP_TIES | (pairs.tie == 0))).astype(int)
    flips = pairs[pairs.flip == 1][["prompt_id", "tie"]].sort_values("prompt_id")
    ties = pairs[h50_reversed & (pairs.tie == 1)]
    scopes = {"all": pairs, **{part: pairs[pairs.part == part] for part in config.PANEL_PARTS}}
    outputs = {
        "q1.json": {"jobs": len(codes), "flip_ties": config.FLIP_TIES, "flips": len(flips), "q1": q1_table(pairs)},
        "flips.csv": flips,
        "reversed_ties.csv": ties[["prompt_id", "flip"]].sort_values("prompt_id"),
        "agreement.json": {"coding": PANEL_CODING, **{k: judge_agreement(p) for k, p in scopes.items()}},
        "length_baseline.json": {k: length_baseline(p) for k, p in scopes.items() if k != "all"},
        "final_codes.csv": final_code_counts(codes, items),
    }
    return pairs, {results_dir / name: results.as_text(obj) for name, obj in outputs.items()}


def author_codes(key: pd.DataFrame, labels: audit.Labels) -> pd.DataFrame:
    """Return each author's C or R per pair, from their letter and the pair's order, and the majority (R if most)."""
    chosen_slot = np.where(key.order == config.CHOSEN_FIRST, "A", "B")
    by_author = {a: np.where(key.id.map(lab).to_numpy() == chosen_slot, C, R) for a, lab in labels.items()}
    codes = pd.DataFrame(by_author, index=key.index)
    return codes.assign(majority=np.where((codes == R).sum(axis=1) > len(labels) / 2, R, C))


def audit_table(key: pd.DataFrame, labels: audit.Labels, pairs: pd.DataFrame) -> pd.DataFrame:
    """Return the key with the author codes and the panel columns; raise ValueError if the panel no longer matches."""
    p = pairs.set_index("item_key").reindex(key.item_key)
    if (p.part != audit_dpo.config.H50).any() or not np.allclose(p.f.to_numpy(float), key.f.to_numpy(float)):
        raise ValueError("the panel run no longer matches the audit key")
    extra = p[["cls", "lc", "lr", *panel.VERDICT_COLUMNS]].reset_index(drop=True)
    return pd.concat([key, author_codes(key, labels), extra], axis=1).assign(tie=key.tie.astype(bool))


def order_consistent_verdicts(table: pd.DataFrame, judge: str) -> np.ndarray:
    """Return a judge's verdict where its two orders agree, else X."""
    o1, o2 = (table[f"v_{judge}_{o}"].to_numpy() for o in config.ORDERS)
    return np.where((o1 == o2) & np.isin(o1, PREFERENCES), o1, X)


def agreement_groups(table: pd.DataFrame, authors: Sequence[str], seed: int) -> dict[str, JSON]:
    """Return kappa, alpha and AC1 with bootstrap intervals among the authors, with the judges and with the six runs."""
    a = table[list(authors)].to_numpy()
    judges = np.stack([order_consistent_verdicts(table, j) for j in config.JUDGES], axis=1)
    groups = {
        "authors": (a, f"raters = the {len(authors)} authors"),
        "authors_and_judges": (
            np.concatenate([a, judges], axis=1),
            "raters = the authors and the 3 judges; a judge counts only where its two orders agree",
        ),
        "authors_and_judge_runs": (
            np.concatenate([a, table[panel.VERDICT_COLUMNS].to_numpy()], axis=1),
            "raters = the authors and the 6 judge x order runs; an invalid verdict is missing",
        ),
    }
    out = {}
    for i, (name, (values, coding)) in enumerate(groups.items()):
        counts = reliability.count_matrix(values, PREFERENCES)
        boot = reliability.bootstrap_summary(counts, config.BOOTSTRAP_REPLICATES, seed + i)
        out[name] = {"coding": coding, **reliability.agreement_summary(counts), "bootstrap_95": boot}
    out["authors"]["pairwise"] = {f"{x}~{y}": share(table[x] == table[y]) for x, y in combinations(authors, 2)}
    return out


def judge_comparison(table: pd.DataFrame) -> dict[str, JSON]:
    """Return raw agreement and Cohen's kappa of the author majority with each judge's order-consistent verdict."""
    out = {}
    for j in config.JUDGES:
        v, m = order_consistent_verdicts(table, j), table.majority.to_numpy()
        out[j] = {"agreement": share(v == m, v != X), "cohen_kappa": reliability.cohen_kappa(m, v, PREFERENCES)}
    return out


def longer_rule_agreement(t: pd.DataFrame) -> reliability.Stat:
    """Return how often picking the longer response agrees with the author majority, on unequal-length pairs."""
    u = t[t.lc != t.lr]
    return share(u.majority.to_numpy() == np.where(u.lr > u.lc, R, C))


def flip_check_precision(table: pd.DataFrame) -> dict[str, JSON]:
    """Return the TA's precision: the share of Part F whose author majority prefers UF-rejected, with its baselines."""
    pf = table[table.part == "F"]
    p = share(pf.majority == R)
    return {
        "precision": p,
        "lower_bound_above_half": p["lo"] is not None and p["lo"] > 0.5,
        "length_rule_agrees_with_majority": longer_rule_agreement(pf),
        "rejected_longer": share(pf.lr > pf.lc),
        "ties": int(pf.tie.sum()),
    }


def agreement_by_part(table: pd.DataFrame) -> dict[str, JSON]:
    """Return, for Parts F and A, the author majority's agreement with the panel and with picking the longer one."""
    out = {}
    for part in PARTS:
        p = table[table.part == part]
        directed = p[p.cls.isin([panel.REVERSED, panel.CONFIRMED])]
        panel_side = np.where(directed.cls == panel.REVERSED, R, C)
        out[part] = {
            "pairs": len(p),
            "agrees_with_panel": share(directed.majority.to_numpy() == panel_side),
            "length_rule_agrees_with_majority": longer_rule_agreement(p),
            "majority_by_class": {
                str(c): {m: int((g.majority == m).sum()) for m in PREFERENCES} for c, g in p.groupby("cls", sort=True)
            },
        }
    return out


def h50_estimates(pairs: pd.DataFrame, table: pd.DataFrame) -> dict[str, JSON]:
    """Return the active PPI estimates of the share of H50, and of its non-tie pairs, whose majority is R."""
    h50 = pairs[pairs.part == audit_dpo.config.H50]
    f_h50, h50_tie = h50.f.to_numpy(np.float64), h50.tie.astype(bool).to_numpy()
    y = (table.majority == R).to_numpy(np.float64)
    f, pi, tie = table.f.to_numpy(np.float64), table.pi.to_numpy(np.float64), table.tie.to_numpy()
    return {
        "all_h50": active_ppi.ppi_report(f_h50, f, y, pi),
        "nontie_h50": active_ppi.ppi_report(f_h50[~h50_tie], f[~tie], y[~tie], pi[~tie]),
    }


def audit_summary(
    key: pd.DataFrame, labels: audit.Labels, pairs: pd.DataFrame, seed: int
) -> tuple[dict[str, JSON], pd.DataFrame]:
    """Score the authors' labels against the pair table; return the summary and the per-pair table."""
    table = audit_table(key, labels, pairs)
    summary = {
        "coding": AUDIT_CODING,
        "bootstrap": {"replicates": config.BOOTSTRAP_REPLICATES, "seed": seed},
        "pairs_by_part": {p: int((table.part == p).sum()) for p in PARTS},
        "agreement": agreement_groups(table, list(labels), seed),
        "majority_vs_judge": judge_comparison(table),
        "precision": flip_check_precision(table),
        "per_part": agreement_by_part(table),
        "estimates": h50_estimates(pairs, table),
    }
    columns = ["item_key", "part", "tie", "f", "pi", "cls", *labels, "majority"]
    return summary, table[columns].sort_values("item_key").reset_index(drop=True)


def compute() -> tuple[pd.DataFrame, dict[Path, str]]:
    """Return the pair table and every results file of runs/panel/ and runs/audit/; raise ValueError until ready."""
    key, labels = audit.read_labelled_audit(config.AUDIT_DIR)
    items = panel.panel_pairs(ultrafeedback.load_ranked_pairs()[0])
    pairs, files = panel_results(config.PANEL_DIR, items, config.RESULTS)
    seed = sampling.hash_int(config.PURPOSES["bootstrap"], config.AUDIT_DIR.name) % 2**63
    summary, table = audit_summary(key, labels, pairs, seed)
    return pairs, files | {
        config.RESULTS / n: results.as_text(x) for n, x in ((SUMMARY_FILE, summary), (PAIRS_FILE, table))
    }


def fmt(x: float | None) -> str:
    """Return a number with three decimals, or n/a."""
    return "n/a" if x is None else f"{x:.3f}"


def print_summary(s: dict[str, JSON]) -> None:
    """Print the audit's headline numbers and where the results are."""
    a = s["agreement"]["authors"]
    stats = {"Fleiss kappa": "fleiss_kappa", "alpha": "krippendorff_alpha", "AC1": "gwet_ac1"}
    print("score: authors " + ", ".join(f"{n} {fmt(a[k]['value'])}" for n, k in stats.items()))
    p = s["precision"]["precision"]
    print(f"  TA's precision (Part F, majority R): {p['k']}/{p['n']}, {fmt(p['p'])} [{fmt(p['lo'])}, {fmt(p['hi'])}]")
    for name, r in s["estimates"].items():
        e = {k: f"{r[k]['theta']:.3f} [{r[k]['lo']:.3f}, {r[k]['hi']:.3f}]" for k in ("l_0", "l_1", "l_star")}
        print(f"  {name}: l=0 {e['l_0']}; l=1 {e['l_1']}; l*={r['l_star']['coef']:.2f} {e['l_star']}")
    print(f"  results in {config.RESULTS}")


def main() -> None:
    """Write every results file and runs/panel/pairs.csv once the panel run is complete and every label is back."""
    if not config.PANEL_DIR.exists():
        print("score: no panel run yet")
        return
    try:
        pairs, files = compute()
    except ValueError as e:
        sys.exit(f"score: {e}")
    results.write({config.PANEL_DIR / "pairs.csv": results.as_text(pairs), **files})
    print_summary(json.loads(files[config.RESULTS / SUMMARY_FILE]))


if __name__ == "__main__":
    main()
