"""Score the panel and the author audit: JSON results for results/, and the pair and audit tables for Hugging Face."""

import json
import logging
import math
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from pydantic import JsonValue

import audit_dpo.log
from audit_dpo import huggingface
from audit_dpo.config import E20, H50
from experiment_01_judge_panel import active_ppi, config, openrouter, panel, reliability

logger = logging.getLogger(__name__)

C, R, X = "C", "R", "X"
PREFERENCES = (C, R)
CODING = "C prefers UF-chosen, R prefers UF-rejected, X is a missing verdict"
CLASSES = ("Reversed", "Confirmed", "Contested", "Missing")
VERDICT_COLUMNS = [f"v_{j}_{o}" for j in config.JUDGES for o in config.ORDERS]
ITEM_COLUMNS = ["item_key", "slice", "rank", "tie", "lc", "lr"]
TIE_SUBSETS = {"all": (0, 1), "nontie": (0,), "ties": (1,)}


def rounded(obj: JsonValue) -> JsonValue:
    """Return a results value with every float rounded to 6 decimals, so reruns match on any machine."""
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    return [rounded(v) for v in obj] if isinstance(obj, list) else obj


def json_text(obj: JsonValue) -> str:
    """Return a results value as indented JSON with a final newline."""
    return json.dumps(rounded(obj), indent=1, ensure_ascii=False) + "\n"


def wilson_interval(k: int, n: int) -> tuple[float, float]:
    """Return the Wilson score 95% interval for k / n, exactly 0 or 1 at the edges."""
    z = active_ppi.Z95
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


def job_table(items: pd.DataFrame, prompt: str = "main") -> pd.DataFrame:
    """Return one row per pair, judge and order: its last line's status (not_sent if none) and its verdict code."""
    lines = pd.concat([panel.read_answers(j).assign(judge=j) for j in config.JUDGES])
    last = lines[lines.prompt == prompt].drop_duplicates(["judge", "item_key", "order"], keep="last")
    names = ["item_key", "judge", "order"]
    grid = pd.MultiIndex.from_product([items.item_key, list(config.JUDGES), config.ORDERS], names=names)
    jobs = grid.to_frame(index=False).merge(last, how="left", on=names)
    letter = jobs.text.map(openrouter.verdict_from_text)
    v = np.select([letter == np.where(jobs.order == config.CHOSEN_FIRST, "A", "B"), letter.notna()], [C, R], X)
    return jobs.assign(status=jobs.status.fillna("not_sent"), v=v)[[*names, "status", "v"]]


def complete_job_table(items: pd.DataFrame, prompt: str = "main") -> pd.DataFrame:
    """Return the job table; stop with one line unless every job's last status is ok or rejected."""
    jobs = job_table(items, prompt)
    if not jobs.status.isin(["ok", "rejected"]).all():
        sys.exit(f"the panel run is not complete (prompt {prompt}); run it again first, nothing is written")
    return jobs


def pair_table(items: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
    """Return one row per pair: its columns, its six verdict codes, n_valid, f (the share that is R) and its class."""
    wide = jobs.assign(col="v_" + jobs.judge + "_" + jobs.order).pivot(index="item_key", columns="col", values="v")
    v = wide.reindex(index=items.item_key, columns=VERDICT_COLUMNS).reset_index(drop=True).rename_axis(columns=None)
    n_r, n_c, k = (v == R).sum(axis=1).to_numpy(), (v == C).sum(axis=1).to_numpy(), len(VERDICT_COLUMNS)
    out = pd.concat([items[ITEM_COLUMNS].reset_index(drop=True), v], axis=1)
    out["n_valid"] = n_r + n_c
    out["f"] = np.where(n_r + n_c > 0, n_r / np.maximum(n_r + n_c, 1), 0.5)
    out["cls"] = np.select([n_r + n_c < k, n_r == k, n_c == k], ["Missing", "Reversed", "Confirmed"], "Contested")
    h50_reversed = (out.slice == H50) & (out.cls == "Reversed")
    out["flip"] = (h50_reversed & (config.FLIP_TIES | (out.tie == 0))).astype(int)
    return out


def judge_verdicts(pairs: pd.DataFrame, judge: str) -> np.ndarray:
    """Return one judge's verdict codes as a pairs x orders array."""
    return pairs[[f"v_{judge}_{o}" for o in config.ORDERS]].to_numpy()


def class_shares(p: pd.DataFrame) -> dict[str, JsonValue]:
    """Return each class's count and Wilson share, and bounds on the Reversed share over the Missing pairs."""
    n = len(p)
    out: dict[str, JsonValue] = {"pairs": n, **{cls: share(p.cls == cls) for cls in CLASSES}}
    out["Contested or Missing"] = share(p.cls.isin(["Contested", "Missing"]))
    # A Missing pair none of whose valid verdicts is C could still be Reversed.
    could = int(((p.cls == "Missing") & (p[VERDICT_COLUMNS] != C).all(axis=1)).sum())
    k = out["Reversed"]["k"]
    lower, upper = (k / n, (k + could) / n) if n else (None, None)
    out["reversed_bounds"] = {"missing_could_be_reversed": could, "lower": lower, "upper": upper}
    return out


def reversal_difference(a: dict[str, JsonValue], b: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Return the Reversed share of ``a`` minus ``b`` with Newcombe's 95% interval and bounds over Missing pairs."""
    d: dict[str, JsonValue] = newcombe_difference(*(x["Reversed"][q] for x in (a, b) for q in ("k", "n")))
    if d["diff"] is not None:
        ba, bb = a["reversed_bounds"], b["reversed_bounds"]
        d["bounds_for_missing"] = {"lower": ba["lower"] - bb["upper"], "upper": ba["upper"] - bb["lower"]}
    return d


def q1_table(pairs: pd.DataFrame) -> dict[str, JsonValue]:
    """Return the class shares per slice over all pairs, non-tie pairs and ties, and H50 minus E20 reversals."""
    slices = {
        s: {name: class_shares(pairs[(pairs.slice == s) & pairs.tie.isin(t)]) for name, t in TIE_SUBSETS.items()}
        for s in config.SLICES
    }
    diff = {name: reversal_difference(slices[H50][name], slices[E20][name]) for name in ("all", "nontie")}
    return {"slices": slices, f"reversed_{H50}_minus_{E20}": diff}


def judge_agreement(pairs: pd.DataFrame) -> dict[str, JsonValue]:
    """Return each judge's order consistency and slot-A share, pairwise agreement, and kappa, alpha and AC1."""
    v = {j: judge_verdicts(pairs, j) for j in config.JUDGES}
    per_judge: dict[str, dict[str, reliability.Stat]] = {}
    for j, (o1, o2) in ((j, x.T) for j, x in v.items()):
        # Slot A holds the UF-chosen answer in o1 and the UF-rejected answer in o2.
        slot_a, valid = np.concatenate([o1 == C, o2 == R]), np.concatenate([o1 != X, o2 != X])
        per_judge[j] = {"order_consistency": share(o1 == o2, (o1 != X) & (o2 != X)), "share_A": share(slot_a, valid)}
    between = {f"{a}~{b}": share(v[a] == v[b], (v[a] != X) & (v[b] != X)) for a, b in combinations(v, 2)}
    by_order = np.concatenate([pairs[[f"v_{j}_{o}" for j in config.JUDGES]].to_numpy() for o in config.ORDERS])
    six_runs = reliability.count_matrix(pairs[VERDICT_COLUMNS].to_numpy(), PREFERENCES)
    return {
        "per_judge": per_judge,
        "pairwise_agreement": between,
        "three_judges": reliability.agreement_summary(reliability.count_matrix(by_order, PREFERENCES)),
        "six_runs": reliability.agreement_summary(six_runs),
    }


def length_baseline(pairs: pd.DataFrame) -> dict[str, JsonValue]:
    """Return, on pairs of unequal length, how often each class and each judge sides with the longer answer."""
    out: dict[str, JsonValue] = {}
    for name in ("all", "nontie"):
        p = pairs[pairs.tie.isin(TIE_SUBSETS[name]) & (pairs.lc != pairs.lr)]
        rej_longer, rev, conf = (p.lr > p.lc).to_numpy(), (p.cls == "Reversed").to_numpy(), p.cls == "Confirmed"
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


def job_counts(jobs: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Return per judge and slice the number of jobs by last status, and how many have a missing verdict."""
    jobs = jobs.assign(slice=jobs.item_key.map(items.set_index("item_key").slice), missing_verdict=jobs.v == X)
    counts = pd.crosstab([jobs.judge, jobs.slice], jobs.status)
    counts = counts.reindex(columns=["ok", "rejected", "error", "not_sent"], fill_value=0)
    return counts.assign(missing_verdict=jobs.groupby(["judge", "slice"]).missing_verdict.sum()).reset_index()


def read_labels() -> pd.DataFrame:
    """Return the authors' labels by sheet id, one column per author; a missing or empty label is NaN."""
    files = {
        a: pd.read_csv(config.LABELS / f"{a}.csv", usecols=["id", "label"], dtype=str, encoding="utf-8-sig")
        for a in config.AUTHORS
    }
    return pd.concat({a: f.set_index("id").label for a, f in files.items()}, axis=1)


def labelled_key() -> pd.DataFrame:
    """Return the audit key with each author's label; stop with one line while any label is not A or B (blinding)."""
    labels = read_labels()
    if labels.empty or not labels.isin(["A", "B"]).all(axis=None):
        sys.exit("labels/ is not complete: every row of each author's file needs A or B; the results stay blind")
    key = pd.read_csv(config.LABELS / "key.csv", dtype={"id": str, "item_key": str})
    if set(labels.index) != set(key.id):
        sys.exit("labels/: the label files' ids are not the ids in key.csv")
    return key.join(labels, on="id")


def author_codes(key: pd.DataFrame) -> pd.DataFrame:
    """Return each author's C or R per pair, from their letter and the pair's order, and the majority (R if most)."""
    chosen_slot = np.where(key.order == config.CHOSEN_FIRST, "A", "B")
    codes = pd.DataFrame({a: np.where(key[a] == chosen_slot, C, R) for a in config.AUTHORS}, index=key.index)
    return codes.assign(majority=np.where((codes == R).sum(axis=1) > len(config.AUTHORS) / 2, R, C))


def audit_table(key: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Return one row per audit pair: its key columns, the authors' codes and majority, and its panel columns."""
    panel_columns = ["f", "tie", "cls", "lc", "lr", *VERDICT_COLUMNS]
    p = pairs.set_index("item_key").loc[key.item_key, panel_columns].reset_index(drop=True)
    table = pd.concat([key[["id", "item_key", "part", "pi", "order"]], author_codes(key), p], axis=1)
    return table.assign(tie=table.tie.astype(bool))


def order_consistent_verdicts(table: pd.DataFrame, judge: str) -> np.ndarray:
    """Return a judge's verdict where its two orders agree, else X."""
    o1, o2 = (table[f"v_{judge}_{o}"].to_numpy() for o in config.ORDERS)
    return np.where((o1 == o2) & np.isin(o1, PREFERENCES), o1, X)


def agreement_groups(table: pd.DataFrame) -> dict[str, JsonValue]:
    """Return kappa, alpha and AC1 with bootstrap intervals among the authors, with the judges and with the six runs."""
    a = table[list(config.AUTHORS)].to_numpy()
    judges = np.stack([order_consistent_verdicts(table, j) for j in config.JUDGES], axis=1)
    groups = {
        "authors": (a, f"raters = the {len(config.AUTHORS)} authors"),
        "authors_and_judges": (
            np.concatenate([a, judges], axis=1),
            "raters = the authors and the 3 judges; a judge counts only where its two orders agree",
        ),
        "authors_and_judge_runs": (
            np.concatenate([a, table[VERDICT_COLUMNS].to_numpy()], axis=1),
            "raters = the authors and the 6 judge x order runs; a missing verdict is missing",
        ),
    }
    out = {}
    for i, (name, (values, coding)) in enumerate(groups.items()):
        counts = reliability.count_matrix(values, PREFERENCES)
        boot = reliability.bootstrap_summary(counts, config.BOOTSTRAP_REPLICATES, config.BOOTSTRAP_SEED + i)
        out[name] = {"coding": coding, **reliability.agreement_summary(counts), "bootstrap_95": boot}
    pairwise = {f"{x}~{y}": share(table[x] == table[y]) for x, y in combinations(config.AUTHORS, 2)}
    out["authors"]["pairwise"] = pairwise
    return out


def judge_comparison(table: pd.DataFrame) -> dict[str, dict[str, reliability.Stat]]:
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


def flip_check_precision(table: pd.DataFrame) -> dict[str, JsonValue]:
    """Return the TA's precision: the share of Part F whose author majority prefers UF-rejected, with its baselines."""
    pf = table[table.part == "F"]
    p = share(pf.majority == R)
    return {
        "precision": p,
        "lower_bound_above_half": p["lo"] is not None and p["lo"] > 0.5,
        "length_rule_agrees_with_majority": longer_rule_agreement(pf),
        "rejected_longer": share(pf.lr > pf.lc, pf.lc != pf.lr),
        "ties": int(pf.tie.sum()),
    }


def agreement_by_part(table: pd.DataFrame) -> dict[str, JsonValue]:
    """Return, for Parts F and A, the author majority's agreement with the panel and with picking the longer one."""
    out = {}
    for part in ("F", "A"):
        p = table[table.part == part]
        directed = p[p.cls.isin(["Reversed", "Confirmed"])]
        panel_side = np.where(directed.cls == "Reversed", R, C)
        out[part] = {
            "pairs": len(p),
            "agrees_with_panel": share(directed.majority.to_numpy() == panel_side),
            "length_rule_agrees_with_majority": longer_rule_agreement(p),
            "majority_by_class": {
                str(c): {m: int((g.majority == m).sum()) for m in PREFERENCES} for c, g in p.groupby("cls", sort=True)
            },
        }
    return out


def h50_estimates(pairs: pd.DataFrame, table: pd.DataFrame) -> dict[str, JsonValue]:
    """Return the active PPI estimates of the share of H50, and of its non-tie pairs, whose majority is R."""
    h50 = pairs[pairs.slice == H50]
    f_h50, h50_tie = h50.f.to_numpy(np.float64), h50.tie.astype(bool).to_numpy()
    y = (table.majority == R).to_numpy(np.float64)
    f, pi, tie = table.f.to_numpy(np.float64), table.pi.to_numpy(np.float64), table.tie.to_numpy()
    return {
        "all_h50": active_ppi.ppi_report(f_h50, f, y, pi),
        "nontie_h50": active_ppi.ppi_report(f_h50[~h50_tie], f[~tie], y[~tie], pi[~tie]),
    }


def audit_summary(table: pd.DataFrame, pairs: pd.DataFrame) -> dict[str, JsonValue]:
    """Return audit.json: the parts, the TA's precision, each part against the panel, and the PPI estimates."""
    return {
        "coding": f"{CODING}; unit = one audit pair",
        "pairs_by_part": {p: int((table.part == p).sum()) for p in ("F", "A")},
        "precision": flip_check_precision(table),
        "per_part": agreement_by_part(table),
        "estimates": h50_estimates(pairs, table),
    }


def reliability_summary(pairs: pd.DataFrame, table: pd.DataFrame) -> dict[str, JsonValue]:
    """Return reliability.json: the judges' agreement per slice, and the audit's agreement pooled and per part."""
    parts = {f"part_{p}": agreement_groups(table[table.part == p]) for p in ("F", "A")}
    return {
        "coding": f"{CODING}; judges: unit = one pair; audit: unit = one audit pair",
        "bootstrap": {"replicates": config.BOOTSTRAP_REPLICATES, "seed": config.BOOTSTRAP_SEED},
        "judges": {s: judge_agreement(pairs[pairs.slice == s]) for s in config.SLICES},
        "audit": {"all": agreement_groups(table), **parts},
        "majority_vs_judge": judge_comparison(table),
    }


def panel_summary(items: pd.DataFrame, jobs: pd.DataFrame, pairs: pd.DataFrame) -> dict[str, JsonValue]:
    """Return summary.json: the job counts, the flips, Q1's classes per slice and the length baseline."""
    return {
        "coding": CODING,
        "job_counts": json.loads(job_counts(jobs, items).to_json(orient="records")),
        "flip_ties": config.FLIP_TIES,
        "flips": int(pairs.flip.sum()),
        "q1": q1_table(pairs),
        "length_baseline": {s: length_baseline(pairs[pairs.slice == s]) for s in config.SLICES},
    }


def published(table: pd.DataFrame) -> bytes:
    """Return a table as Parquet for Hugging Face, keyed and sorted by prompt_id."""
    by_id = table.rename(columns={"item_key": "prompt_id"}).sort_values("prompt_id", ignore_index=True)
    return huggingface.parquet(by_id)


def outputs() -> tuple[dict[str, str], dict[str, bytes]]:
    """Return the JSON results for results/ and the Parquet tables for Hugging Face, from the answers and the labels."""
    key = labelled_key()
    items = panel.panel_pairs()
    jobs = complete_job_table(items)
    pairs = pair_table(items, jobs)
    table = audit_table(key, pairs)
    results = {
        "summary.json": json_text(panel_summary(items, jobs, pairs)),
        "reliability.json": json_text(reliability_summary(pairs, table)),
        "audit.json": json_text(audit_summary(table, pairs)),
    }
    columns = ["item_key", "part", "tie", "f", "pi", "cls", *config.AUTHORS, "majority"]
    return results, {"pairs.parquet": published(pairs), "audit.parquet": published(table[columns])}


def fmt(x: float | None) -> str:
    """Return a number with three decimals, or n/a."""
    return "n/a" if x is None else f"{x:.3f}"


def log_summary(reliability: dict[str, JsonValue], s: dict[str, JsonValue]) -> None:
    """Log the audit's headline numbers: author agreement, the TA's precision and the PPI estimates."""
    a = reliability["audit"]["all"]["authors"]
    stats = {"Fleiss kappa": "fleiss_kappa", "alpha": "krippendorff_alpha", "AC1": "gwet_ac1"}
    logger.info("authors %s", ", ".join(f"{name} {fmt(a[k]['value'])}" for name, k in stats.items()))
    p = s["precision"]["precision"]
    logger.info(
        "TA's precision (Part F, majority R): %s/%s, %s [%s, %s]",
        p["k"],
        p["n"],
        fmt(p["p"]),
        fmt(p["lo"]),
        fmt(p["hi"]),
    )
    for name, r in s["estimates"].items():
        e = {k: f"{fmt(r[k]['theta'])} [{fmt(r[k]['lo'])}, {fmt(r[k]['hi'])}]" for k in ("l_0", "l_1", "l_star")}
        logger.info("%s: l=0 %s; l=1 %s; l*=%s %s", name, e["l_0"], e["l_1"], fmt(r["l_star"]["coef"]), e["l_star"])


def main() -> None:
    """Once every audit pair has three labels, write the JSON results; publish.py uploads the tables."""
    results, _ = outputs()
    config.RESULTS.mkdir(exist_ok=True)
    for name, text in results.items():
        (config.RESULTS / name).write_bytes(text.encode("utf-8"))
    log_summary(json.loads(results["reliability.json"]), json.loads(results["audit.json"]))
    logger.info("results in %s; make experiment1:publish uploads the pair and audit tables", config.RESULTS)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
