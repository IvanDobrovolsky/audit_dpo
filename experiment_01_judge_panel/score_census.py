"""Score the judge-panel census: pair classes, Q1, judge agreement, the length baseline, splits and the flip list."""

from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import agreement
import audit_labels
import config
from audit_dpo import constants, pipeline
from audit_dpo.hashspec import JSON, file_sha256
from census_verdicts import (
    CLASSES,
    CONFIRMED,
    CONTESTED,
    FINAL_CODES,
    JUDGES,
    MISSING,
    ORDERS,
    REVERSED,
    VERDICT_COLUMNS,
    C,
    NotReadyError,
    R,
    X,
    check_census_build,
    load_items,
    load_requests,
    pair_table,
)
from openrouter import DONE

H50, E20 = config.CENSUS_PARTS
TIE_SUBSETS = {"all": (0, 1), "nontie": (0,), "ties": (1,)}
CODING = (
    "C prefers UF-chosen, R prefers UF-rejected, X has no value; three_judges: unit = pair x order, raters = judges; "
    "six_runs: unit = pair, raters = judge x order; kappa on units with all raters valid, alpha and AC1 on 2+ values"
)


def judge_verdicts(pairs: pd.DataFrame, judge: str) -> np.ndarray:
    """Return one judge's verdict codes as a pairs x orders array."""
    return pairs[[f"v_{judge}_{o}" for o in ORDERS]].to_numpy()


def class_shares(p: pd.DataFrame) -> dict[str, JSON]:
    """Return each class's count and Wilson share, and bounds on the Reversed share over the Missing pairs."""
    n, every = len(p), np.ones(len(p), dtype=bool)
    out: dict[str, JSON] = {"pairs": n, **{cls: agreement.share(p.cls == cls, every) for cls in CLASSES}}
    out["Contested or Missing"] = agreement.share(p.cls.isin([CONTESTED, MISSING]), every)
    # A Missing pair none of whose valid verdicts is C could still be Reversed.
    could, k = int(((p.cls == MISSING) & (p[VERDICT_COLUMNS] != C).all(axis=1)).sum()), out[REVERSED]["k"]
    lower, upper = (k / n, (k + could) / n) if n else (None, None)
    out["reversed_bounds"] = {"missing_could_be_reversed": could, "lower": lower, "upper": upper}
    return out


def reversal_difference(a: dict[str, JSON], b: dict[str, JSON]) -> dict[str, JSON]:
    """Return the Reversed share of ``a`` minus ``b`` with Newcombe's 95% interval and bounds over Missing pairs."""
    d: dict[str, JSON] = dict(agreement.newcombe_difference(*(x[REVERSED][q] for x in (a, b) for q in ("k", "n"))))
    if d["diff"] is not None:
        ba, bb = a["reversed_bounds"], b["reversed_bounds"]
        d["bounds_for_missing"] = {"lower": ba["lower"] - bb["upper"], "upper": ba["upper"] - bb["lower"]}
    return d


def q1_table(pairs: pd.DataFrame) -> dict[str, JSON]:
    """Return the class shares per part over all pairs, non-tie pairs and ties, and H50 minus E20 reversals."""
    parts = {
        part: {s: class_shares(pairs[(pairs.part == part) & pairs.tie.isin(t)]) for s, t in TIE_SUBSETS.items()}
        for part in config.CENSUS_PARTS
    }
    diff = {s: reversal_difference(parts[H50][s], parts[E20][s]) for s in ("all", "nontie")}
    return {"parts": parts, f"reversed_{H50}_minus_{E20}": diff}


def judge_agreement(pairs: pd.DataFrame) -> dict[str, JSON]:
    """Return each judge's order consistency and slot-A share, pairwise agreement, and kappa, alpha and AC1."""
    v = {j: judge_verdicts(pairs, j) for j in JUDGES}
    per_judge: dict[str, JSON] = {}
    for j, (o1, o2) in ((j, v[j].T) for j in JUDGES):
        # Slot A holds the UF-chosen answer in o1 and the UF-rejected answer in o2.
        slot_a, valid = np.concatenate([o1 == C, o2 == R]), np.concatenate([o1 != X, o2 != X])
        consistent = agreement.share(o1 == o2, (o1 != X) & (o2 != X))
        per_judge[j] = {"order_consistency": consistent, "share_A": agreement.share(slot_a, valid)}
    between = {f"{a}~{b}": agreement.share(v[a] == v[b], (v[a] != X) & (v[b] != X)) for a, b in combinations(JUDGES, 2)}
    by_order = np.concatenate([pairs[[f"v_{j}_{o}" for j in JUDGES]].to_numpy() for o in ORDERS])
    return {
        "per_judge": per_judge,
        "pairwise_agreement": between,
        "three_judges": agreement.agreement_summary(agreement.count_matrix(by_order, (C, R))),
        "six_runs": agreement.agreement_summary(agreement.count_matrix(pairs[VERDICT_COLUMNS].to_numpy(), (C, R))),
    }


def length_baseline(pairs: pd.DataFrame) -> dict[str, JSON]:
    """Return, on pairs of unequal length, how often each class and each judge sides with the longer answer."""
    out: dict[str, JSON] = {}
    for name in ("all", "nontie"):
        p = pairs[pairs.tie.isin(TIE_SUBSETS[name]) & (pairs.lc != pairs.lr)]
        rej_longer, rev, conf = (p.lr > p.lc).to_numpy(), (p.cls == REVERSED).to_numpy(), (p.cls == CONFIRMED)
        longer = np.tile(np.where(rej_longer, R, C), len(ORDERS))
        verdicts = {j: judge_verdicts(p, j).T.ravel() for j in JUDGES}
        out[name] = {
            "pairs": len(p),
            "reversed_rejected_longer": agreement.share(rej_longer, rev),
            "base_rejected_longer": agreement.share(rej_longer, np.ones(len(p), dtype=bool)),
            "confirmed_chosen_longer": agreement.share(~rej_longer, conf),
            "judge_backs_uf_label": {j: agreement.share(v == C, v != X) for j, v in verdicts.items()},
            "judge_picks_longer": {j: agreement.share(v == longer, v != X) for j, v in verdicts.items()},
        }
    return out


def final_code_counts(requests: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Return the number of requests per judge, part and final code (NOT_SENT when there is no final record)."""
    part = requests.item_key.map(dict(zip(items.item_key, items.part, strict=True))).rename("part")
    t = pd.crosstab([requests.judge, part], requests.code)
    return t.reindex(columns=list(FINAL_CODES), fill_value=0).reset_index()


def split_levels(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return each pair's level in every report-only split: score gap, longer answer, source, task and ratings."""
    gap, b = pairs.gap.to_numpy(dtype=float), config.GAP_BINS
    gap_names = ["negative", "0 (tie)", *(f"({lo:g}, {hi:g}]" for lo, hi in pairwise(b))]
    lc, lr = pairs.lc.to_numpy(), pairs.lr.to_numpy()
    fc, fr = pairs.fg_chosen.to_numpy(dtype=float), pairs.fg_rejected.to_numpy(dtype=float)
    aspects = ["missing", "agree with the label", "reverse the label"]
    levels = {
        "gap": np.select([gap < 0, gap == 0, *(gap <= hi for hi in b[1:])], gap_names, f"above {b[-1]:g}"),
        "longer": np.select([lc > lr, lr > lc], ["UF-chosen longer", "UF-rejected longer"], "same length"),
        "source": pairs.source.to_numpy(),
        "task": np.where(pairs.task == 1, "task", "chat"),
        "aspects": np.select([np.isnan(fc) | np.isnan(fr), fc > fr, fr > fc], aspects, "equal"),
    }
    return pd.DataFrame(levels, index=pairs.index)


def splits_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return class counts and the Reversed share (Wilson 95%) per part and level of each report-only split."""
    levels, rows = split_levels(pairs), []
    for split in levels.columns:
        for (part, level), p in pairs.groupby([pairs.part, levels[split]], sort=True):
            counts = {cls: int((p.cls == cls).sum()) for cls in CLASSES}
            w = agreement.wilson_proportion(counts[REVERSED], len(p))
            share_ci = {"reversed_share": w["p"], "reversed_lo": w["lo"], "reversed_hi": w["hi"]}
            rows.append({"split": split, "part": part, "level": level, "pairs": len(p), **counts, **share_ci})
    return pd.DataFrame(rows)


def uf_score_gaps() -> pd.Series:
    """Return score_chosen - score_rejected by prompt_id from the pinned UF-binarized file, after its hash check."""
    path = constants.repo_path(pipeline.verify_input("uf_binarized")["path"])
    t = pq.read_table(path, columns=["prompt_id", "score_chosen", "score_rejected"]).to_pandas()
    t = t.drop_duplicates("prompt_id", keep=False)
    return pd.Series((t.score_chosen - t.score_rejected).to_numpy(), index=t.prompt_id.to_numpy())


def census_record(run_dir: Path, requests: pd.DataFrame) -> dict[str, JSON]:
    """Return the run id, the SHA-256 of its raw log and its open requests by code (not VALID, INVALID or REJECTED)."""
    raw = run_dir / "raw.jsonl"
    open_codes = dict(sorted(Counter(requests.code[~requests.code.isin(DONE)]).items()))
    record = {"run_id": run_dir.name, "raw_sha256": file_sha256(raw) if raw.exists() else None}
    return {**record, "requests": len(requests), "open_requests": open_codes, "complete": not open_codes}


def write_result(path: Path, obj: pd.DataFrame | JSON) -> None:
    """Write a table as CSV or a value as JSON, with floats rounded to 6 decimals so last bits never show in a diff."""
    if isinstance(obj, pd.DataFrame):
        obj.round(6).to_csv(path, index=False, lineterminator="\n")
        return
    value = json.loads(json.dumps(obj, allow_nan=False), parse_float=lambda s: round(float(s), 6))
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")


def score_run(run_dir: Path, gaps: pd.Series, results: Path) -> bool:
    """Write ``pairs.csv`` to the run and the census results to ``results``; return whether the census is complete."""
    items, requests = load_items(run_dir), load_requests(run_dir)
    pairs = pair_table(items, requests).assign(gap=lambda p: p.prompt_id.map(gaps))
    if pairs.gap.isna().any() or ((pairs.gap == 0) != (pairs.tie == 1)).any():
        raise NotReadyError("items.csv does not match the scores in the pinned UF-binarized file")
    pairs["flip"] = ((pairs.part == H50) & (pairs.cls == REVERSED) & (config.FLIP_TIES | (pairs.tie == 0))).astype(int)
    census = census_record(run_dir, requests)
    write_result(run_dir / "pairs.csv", pairs)
    flips = pairs[pairs.flip == 1][["prompt_id", "tie"]].sort_values("prompt_id")
    ties = pairs[(pairs.part == H50) & (pairs.tie == 1) & (pairs.cls == REVERSED)]
    scopes = {"all": pairs, **{part: pairs[pairs.part == part] for part in config.CENSUS_PARTS}}
    name, stale = ("flips.csv", "flips_INCOMPLETE.csv") if census["complete"] else ("flips_INCOMPLETE.csv", "flips.csv")
    outputs = {
        "q1.json": {"census": census, "flip_ties": config.FLIP_TIES, "flips": len(flips), "q1": q1_table(pairs)},
        name: flips,
        "reversed_ties.csv": ties[["prompt_id", "flip"]].sort_values("prompt_id"),
        "agreement.json": {"coding": CODING, **{k: judge_agreement(p) for k, p in scopes.items()}},
        "length_baseline.json": {k: length_baseline(p) for k, p in scopes.items() if k != "all"},
        "final_codes.csv": final_code_counts(requests, items),
        "splits.csv": splits_table(pairs),
    }
    results.mkdir(parents=True, exist_ok=True)
    for file_name, obj in outputs.items():
        write_result(results / file_name, obj)
    (results / stale).unlink(missing_ok=True)
    return census["complete"]


def main() -> None:
    """Score the census once the audit drawn from it is fully labelled; exit 1 on a refusal or an incomplete census."""
    run_dir = config.RUNS / config.CENSUS_RUN
    if not run_dir.exists():
        print("score_census: no census run yet")
        return
    try:
        check_census_build(run_dir)
        audit_labels.read_labelled_audit(config.RUNS / config.AUDIT_RUN, run_dir)
        complete = score_run(run_dir, uf_score_gaps(), config.RESULTS)
    except ValueError as e:
        sys.exit(f"score_census: {e}")
    if not complete:
        sys.exit(f"score_census: {run_dir.name} has open requests (q1.json); wrote flips_INCOMPLETE.csv, not flips.csv")
    print(f"score_census: {run_dir.name} is complete; results in {config.RESULTS}")


if __name__ == "__main__":
    main()
