"""Score the authors' filled audit sheets: agreement, the TA's precision and the active PPI estimates for H50."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import active_ppi
import agreement
import audit_labels
import census_verdicts
import config
import score_census
from audit_dpo import sampling
from audit_dpo.hashing import JSON, file_sha256

CODES = ("C", "R")
CODING = "C = prefers the UF-chosen response, R = prefers the UF-rejected response; unit = one audit pair"
SUMMARY_FILE, PAIRS_FILE = "audit.json", "audit_pairs.csv"
PARTS = ("F", "A")


def author_codes(key: pd.DataFrame, labels: audit_labels.Labels) -> pd.DataFrame:
    """Return each author's C or R per pair, from their letter and answer order, and the majority (R if most say R)."""
    codes = pd.DataFrame(index=key.index)
    for author, lab in labels.items():
        chosen_slot = np.where(key[f"order_{author}"] == "o1", "A", "B")
        codes[author] = np.where(key.id.map(lab).to_numpy() == chosen_slot, "C", "R")
    return codes.assign(majority=np.where((codes == "R").sum(axis=1) > len(labels) / 2, "R", "C"))


def audit_table(key: pd.DataFrame, labels: audit_labels.Labels, pairs: pd.DataFrame) -> pd.DataFrame:
    """Return the key with the author codes and the census columns; raise ValueError if the census no longer matches."""
    census = pairs.set_index("item_key").reindex(key.item_key)
    if (census.part != "H50").any() or not np.allclose(census.f.to_numpy(float), key.f.to_numpy(float)):
        raise ValueError("the census no longer matches the key")
    extra = census[["cls", "lc", "lr", *census_verdicts.VERDICT_COLUMNS]].reset_index(drop=True)
    return pd.concat([key, author_codes(key, labels), extra], axis=1).assign(tie=key.tie.astype(bool))


def order_consistent_verdicts(table: pd.DataFrame, judge: str) -> np.ndarray:
    """Return a judge's verdict where its two orders agree, else X."""
    o1, o2 = table[f"v_{judge}_o1"].to_numpy(), table[f"v_{judge}_o2"].to_numpy()
    return np.where((o1 == o2) & np.isin(o1, CODES), o1, "X")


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
            np.concatenate([a, table[census_verdicts.VERDICT_COLUMNS].to_numpy()], axis=1),
            "raters = the authors and the 6 judge x order runs; an invalid verdict is missing",
        ),
    }
    out = {}
    for i, (name, (values, coding)) in enumerate(groups.items()):
        counts = agreement.count_matrix(values, CODES)
        boot = agreement.bootstrap_summary(counts, config.BOOTSTRAP_REPLICATES, seed + i)
        out[name] = {"coding": coding, **agreement.agreement_summary(counts), "bootstrap_95": boot}
    out["authors"]["pairwise"] = {
        f"{x}~{y}": agreement.share(table[x] == table[y]) for x, y in combinations(authors, 2)
    }
    return out


def judge_comparison(table: pd.DataFrame) -> dict[str, JSON]:
    """Return raw agreement and Cohen's kappa of the author majority with each judge's order-consistent verdict."""
    out = {}
    for j in config.JUDGES:
        v, m = order_consistent_verdicts(table, j), table.majority.to_numpy()
        out[j] = {"agreement": agreement.share(v == m, v != "X"), "cohen_kappa": agreement.cohen_kappa(m, v, CODES)}
    return out


def longer_rule_agreement(t: pd.DataFrame) -> agreement.Stat:
    """Return how often picking the longer response agrees with the author majority, on unequal-length pairs."""
    u = t[t.lc != t.lr]
    return agreement.share(u.majority.to_numpy() == np.where(u.lr > u.lc, "R", "C"))


def flip_check_precision(table: pd.DataFrame) -> dict[str, JSON]:
    """Return the TA's precision: the share of Part F whose author majority prefers UF-rejected, with its baselines."""
    pf = table[table.part == "F"]
    p = agreement.share(pf.majority == "R")
    return {
        "precision": p,
        "lower_bound_above_half": p["lo"] is not None and p["lo"] > 0.5,
        "length_rule_agrees_with_majority": longer_rule_agreement(pf),
        "rejected_longer": agreement.share(pf.lr > pf.lc),
        "ties": int(pf.tie.sum()),
    }


def agreement_by_part(table: pd.DataFrame) -> dict[str, JSON]:
    """Return, for Parts F and A, the author majority's agreement with the panel and with picking the longer one."""
    out = {}
    for part in PARTS:
        p = table[table.part == part]
        directed = p[p.cls.isin([census_verdicts.REVERSED, census_verdicts.CONFIRMED])]
        panel = np.where(directed.cls == census_verdicts.REVERSED, "R", "C")
        out[part] = {
            "pairs": len(p),
            "agrees_with_panel": agreement.share(directed.majority.to_numpy() == panel),
            "length_rule_agrees_with_majority": longer_rule_agreement(p),
            "majority_by_class": {
                str(c): {m: int((g.majority == m).sum()) for m in CODES} for c, g in p.groupby("cls", sort=True)
            },
        }
    return out


def h50_estimates(pairs: pd.DataFrame, table: pd.DataFrame) -> dict[str, JSON]:
    """Return the active PPI estimates of the share of H50, and of its non-tie pairs, whose majority is R."""
    h50 = pairs[pairs.part == "H50"]
    f_h50, h50_tie = h50.f.to_numpy(np.float64), h50.tie.astype(bool).to_numpy()
    y = (table.majority == "R").to_numpy(np.float64)
    f, pi, tie = table.f.to_numpy(np.float64), table.pi.to_numpy(np.float64), table.tie.to_numpy()
    return {
        "all_h50": active_ppi.ppi_report(f_h50, f, y, pi),
        "nontie_h50": active_ppi.ppi_report(f_h50[~h50_tie], f[~tie], y[~tie], pi[~tie]),
    }


def score_audit_run(audit_dir: Path, census_dir: Path) -> tuple[dict[str, JSON], pd.DataFrame]:
    """Score the filled sheets in ``audit_dir/labels`` against the census and return the summary and per-pair table."""
    m, key, labels = audit_labels.read_labelled_audit(audit_dir, census_dir)
    pairs = census_verdicts.load_pairs(census_dir)
    table = audit_table(key, labels, pairs)
    seed = sampling.hash_int(config.PURPOSES["bootstrap"], m["run_id"]) % 2**63
    summary = {
        "audit_run_id": m["run_id"],
        "census_run_id": m["census_run_id"],
        "census_raw_sha256": m["census_raw_sha256"],
        "labels_sha256": {a: file_sha256(audit_dir / "labels" / f"{a}.csv") for a in labels},
        "coding": CODING,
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


def fmt(x: float | None) -> str:
    """Return a number with three decimals, or n/a."""
    return "n/a" if x is None else f"{x:.3f}"


def print_summary(s: dict[str, JSON]) -> None:
    """Print the headline numbers."""
    a = s["agreement"]["authors"]
    stats = {"Fleiss kappa": "fleiss_kappa", "alpha": "krippendorff_alpha", "AC1": "gwet_ac1"}
    shown = ", ".join(f"{n} {fmt(a[k]['value'])}" for n, k in stats.items())
    print(f"score_audit {s['audit_run_id']}: authors {shown}")
    p = s["precision"]["precision"]
    print(f"  TA's precision (Part F, majority R): {p['k']}/{p['n']}, {fmt(p['p'])} [{fmt(p['lo'])}, {fmt(p['hi'])}]")
    for name, r in s["estimates"].items():
        e = {k: f"{r[k]['theta']:.3f} [{r[k]['lo']:.3f}, {r[k]['hi']:.3f}]" for k in ("l_0", "l_1", "l_star")}
        print(f"  {name}: l=0 {e['l_0']}; l=1 {e['l_1']}; l*={r['l_star']['coef']:.2f} {e['l_star']}")
    print(f"  full results: {config.RESULTS / SUMMARY_FILE}")


def main() -> None:
    """Score ``runs/<config.AUDIT_RUN>/labels`` against ``runs/<config.CENSUS_RUN>`` and write the results."""
    audit_dir = config.RUNS / config.AUDIT_RUN
    if not audit_dir.exists():
        print("score_audit: no audit run yet")
        return
    try:
        summary, table = score_audit_run(audit_dir, config.RUNS / config.CENSUS_RUN)
    except ValueError as e:
        sys.exit(f"score_audit: {e}")
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    score_census.write_result(config.RESULTS / SUMMARY_FILE, summary)
    score_census.write_result(config.RESULTS / PAIRS_FILE, table)
    print_summary(summary)


if __name__ == "__main__":
    main()
