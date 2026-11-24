"""Score the authors' filled audit sheets: agreement, the TA's precision and the active PPI estimates for H50."""

from __future__ import annotations

import json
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
from audit_dpo import sampling
from audit_dpo.hashspec import JSON, file_sha256

CODES = ("C", "R")
JUDGE_RUNS = census_verdicts.VERDICT_COLUMNS
CODING = "C = prefers the UF-chosen response, R = prefers the UF-rejected response; unit = one audit pair"
SUMMARY_FILE, PAIRS_FILE = "audit.json", "audit_pairs.csv"
PARTS = ("F", "A")


def code_labels(key: pd.DataFrame, labels: dict[str, dict[str, str]]) -> pd.DataFrame:
    """Return C or R per pair and author, from the author's letter and their answer order."""
    out = {}
    for author, lab in labels.items():
        chosen_slot = np.where(key[f"order_{author}"] == "o1", "A", "B")
        out[author] = np.where(key.id.map(lab).to_numpy() == chosen_slot, "C", "R")
    return pd.DataFrame(out, index=key.index)


def author_codes(key: pd.DataFrame, labels: dict[str, dict[str, str]]) -> pd.DataFrame:
    """Return each author's code per pair of the key and the majority: R when more than half the authors say R."""
    codes = code_labels(key, labels)
    n_r = (codes == "R").sum(axis=1).to_numpy()
    return codes.assign(majority=np.where(n_r > len(labels) / 2, "R", "C"))


def audit_table(key: pd.DataFrame, codes: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Return the key with the author codes and majority (``author_codes``) and the census columns.

    Raises:
        ValueError: If a drawn pair is not in H50 or its census f differs from the key.
    """
    census = pairs.set_index("item_key").reindex(key.item_key)
    if (census.part != "H50").any() or not np.allclose(census.f.to_numpy(float), key.f.to_numpy(float)):
        raise ValueError("the census no longer matches the key")
    extra = census[["cls", "lc", "lr", *JUDGE_RUNS]].reset_index(drop=True)
    return pd.concat([key, codes, extra], axis=1).assign(tie=key.tie.astype(bool))


def order_consistent_verdicts(table: pd.DataFrame, judge: str) -> np.ndarray:
    """Return a judge's verdict where its two orders agree, else X."""
    o1, o2 = table[f"v_{judge}_o1"].to_numpy(), table[f"v_{judge}_o2"].to_numpy()
    return np.where((o1 == o2) & np.isin(o1, CODES), o1, "X")


def rater_agreement(values: np.ndarray, coding: str, seed: int) -> dict[str, JSON]:
    """Return Fleiss' kappa, Krippendorff's alpha and Gwet's AC1 on units x raters values, with bootstrap intervals."""
    counts = agreement.count_matrix(values.tolist(), CODES)
    return {
        "coding": coding,
        **agreement.agreement_summary(counts),
        "bootstrap_95": agreement.bootstrap_summary(counts, config.BOOTSTRAP_REPLICATES, seed),
    }


def agreement_groups(table: pd.DataFrame, authors: Sequence[str], seed: int) -> dict[str, JSON]:
    """Return agreement among the authors, with the judges' order-consistent verdicts and with the six judge runs."""
    a = table[list(authors)].to_numpy()
    judges = np.stack([order_consistent_verdicts(table, j) for j in config.JUDGES], axis=1)
    groups = {
        "authors": (a, f"raters = the {len(authors)} authors"),
        "authors_and_judges": (
            np.concatenate([a, judges], axis=1),
            "raters = the authors and the 3 judges; a judge counts only where its two orders agree",
        ),
        "authors_and_judge_runs": (
            np.concatenate([a, table[JUDGE_RUNS].to_numpy()], axis=1),
            "raters = the authors and the 6 judge x order runs; an invalid verdict is missing",
        ),
    }
    out = {g: rater_agreement(v, c, seed + i) for i, (g, (v, c)) in enumerate(groups.items())}
    out["authors"]["pairwise"] = {
        f"{x}~{y}": agreement.wilson_proportion(int((table[x] == table[y]).sum()), len(table))
        for x, y in combinations(authors, 2)
    }
    return out


def judge_comparison(table: pd.DataFrame) -> dict[str, JSON]:
    """Return raw agreement and Cohen's kappa of the author majority with each judge's order-consistent verdict."""
    out = {}
    for j in config.JUDGES:
        v, m = order_consistent_verdicts(table, j), table.majority.to_numpy()
        ok = v != "X"
        out[j] = {
            "agreement": agreement.wilson_proportion(int((v[ok] == m[ok]).sum()), int(ok.sum())),
            "cohen_kappa": agreement.cohen_kappa(list(m), list(v), CODES),
        }
    return out


def longer_rule_agreement(t: pd.DataFrame) -> agreement.Proportion:
    """Return how often picking the longer response agrees with the author majority, on unequal-length pairs."""
    u = t[t.lc != t.lr]
    longer = np.where(u.lr > u.lc, "R", "C")
    return agreement.wilson_proportion(int((u.majority.to_numpy() == longer).sum()), len(u))


def flip_check_precision(table: pd.DataFrame) -> dict[str, JSON]:
    """Return the TA's precision: the share of Part F whose author majority prefers UF-rejected, with its baselines."""
    pf = table[table.part == "F"]
    p = agreement.wilson_proportion(int((pf.majority == "R").sum()), len(pf))
    return {
        "precision": p,
        "lower_bound_above_half": p["lo"] is not None and p["lo"] > 0.5,
        "length_rule_agrees_with_majority": longer_rule_agreement(pf),
        "rejected_longer": agreement.wilson_proportion(int((pf.lr > pf.lc).sum()), len(pf)),
        "ties": int(pf.tie.sum()),
    }


def agreement_by_part(table: pd.DataFrame) -> dict[str, JSON]:
    """Return, for Parts F and A, the author majority's agreement with the panel and with picking the longer one."""
    out = {}
    for part in PARTS:
        p = table[table.part == part]
        directed = p[p.cls.isin([census_verdicts.REVERSED, census_verdicts.CONFIRMED])]
        panel = np.where(directed.cls == census_verdicts.REVERSED, "R", "C")
        agrees = int((directed.majority.to_numpy() == panel).sum())
        out[part] = {
            "pairs": len(p),
            "agrees_with_panel": agreement.wilson_proportion(agrees, len(directed)),
            "length_rule_agrees_with_majority": longer_rule_agreement(p),
            "majority_by_class": {
                str(c): {m: int((g.majority == m).sum()) for m in CODES} for c, g in p.groupby("cls", sort=True)
            },
        }
    return out


def h50_estimates(pairs: pd.DataFrame, table: pd.DataFrame) -> dict[str, JSON]:
    """Return the active PPI estimates of the share of H50, and of its non-tie pairs, whose majority is R."""
    h50 = pairs[pairs.part == "H50"]
    h50_tie = h50.tie.astype(bool).to_numpy()
    y = (table.majority == "R").to_numpy(np.float64)
    f, pi, tie = table.f.to_numpy(np.float64), table.pi.to_numpy(np.float64), table.tie.to_numpy()
    f_h50 = h50.f.to_numpy(np.float64)
    return {
        "all_h50": active_ppi.ppi_report(f_h50, f, y, pi),
        "nontie_h50": active_ppi.ppi_report(f_h50[~h50_tie], f[~tie], y[~tie], pi[~tie]),
    }


def score_audit_run(audit_dir: Path, census_dir: Path) -> tuple[dict[str, JSON], pd.DataFrame]:
    """Score the filled sheets in ``audit_dir/labels`` against the census and return the summary and per-pair table."""
    audit = audit_labels.read_labelled_audit(audit_dir, census_dir)
    m, key, authors = audit.manifest, audit.key, list(audit.labels)
    pairs = census_verdicts.load_pairs(census_dir)
    table = audit_table(key, author_codes(key, audit.labels), pairs)
    seed = sampling.h_int(config.PURPOSES["bootstrap"], m["run_id"]) % 2**63
    summary = {
        "audit_run_id": m["run_id"],
        "census_run_id": m["census_run_id"],
        "census_raw_sha256": m["census_raw_sha256"],
        "labels_sha256": {a: file_sha256(audit_dir / "labels" / f"{a}.csv") for a in authors},
        "coding": CODING,
        "bootstrap": {"replicates": config.BOOTSTRAP_REPLICATES, "seed": seed},
        "pairs_by_part": {p: int((table.part == p).sum()) for p in PARTS},
        "agreement": agreement_groups(table, authors, seed),
        "majority_vs_judge": judge_comparison(table),
        "precision": flip_check_precision(table),
        "per_part": agreement_by_part(table),
        "estimates": h50_estimates(pairs, table),
    }
    columns = ["item_key", "part", "tie", "f", "pi", "cls", *authors, "majority"]
    return summary, table[columns].sort_values("item_key").reset_index(drop=True)


def round_floats(obj: JSON) -> JSON:
    """Return ``obj`` with every float rounded to 10 significant digits, so a rerun compares byte for byte."""
    if isinstance(obj, float):
        return float(f"{obj:.10g}")
    if isinstance(obj, dict):
        return {k: round_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(v) for v in obj]
    return obj


def write_results(summary: dict[str, JSON], table: pd.DataFrame, results_dir: Path) -> None:
    """Write the summary JSON and the per-pair CSV to ``results_dir``."""
    results_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(round_floats(summary), indent=1, ensure_ascii=False) + "\n"
    (results_dir / SUMMARY_FILE).write_text(text, encoding="utf-8", newline="")
    table.to_csv(results_dir / PAIRS_FILE, index=False, lineterminator="\n", float_format="%.10g")


def format_number(x: float | None) -> str:
    """Return a number with three decimals, or n/a."""
    return "n/a" if x is None else f"{x:.3f}"


def format_interval(value: float | None, lo: float | None, hi: float | None) -> str:
    """Return a value with its interval as text: value [lo, hi]."""
    return f"{format_number(value)} [{format_number(lo)}, {format_number(hi)}]"


def print_summary(s: dict[str, JSON]) -> None:
    """Print the headline numbers."""
    a = s["agreement"]["authors"]
    stats = {"Fleiss kappa": "fleiss_kappa", "alpha": "krippendorff_alpha", "AC1": "gwet_ac1"}
    shown = [f"{n} {format_number(a[k]['value'])}" for n, k in stats.items()]
    print(f"score_audit {s['audit_run_id']}: authors {', '.join(shown)}")
    p = s["precision"]["precision"]
    print(f"  TA's precision (Part F, majority R): {p['k']}/{p['n']}, {format_interval(p['p'], p['lo'], p['hi'])}")
    for name, r in s["estimates"].items():
        e = {k: format_interval(r[k]["theta"], r[k]["lo"], r[k]["hi"]) for k in ("l_0", "l_1", "l_star")}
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
    write_results(summary, table, config.RESULTS)
    print_summary(summary)


if __name__ == "__main__":
    main()
