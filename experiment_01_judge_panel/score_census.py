"""Score the judge-panel census: pair classes, Q1, judge agreement, the length baseline and the flip list."""

from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import agreement
import audit_labels
import build_requests
import census_verdicts as cv
import config
from audit_dpo.hashing import JSON, file_sha256
from census_verdicts import C, R, X
from openrouter import DONE

H50, E20 = config.CENSUS_PARTS
TIE_SUBSETS = {"all": (0, 1), "nontie": (0,), "ties": (1,)}
CODING = (
    "C prefers UF-chosen, R prefers UF-rejected, X has no value; three_judges: unit = pair x order, raters = judges; "
    "six_runs: unit = pair, raters = judge x order; kappa on units with all raters valid, alpha and AC1 on 2+ values"
)


def judge_verdicts(pairs: pd.DataFrame, judge: str) -> np.ndarray:
    """Return one judge's verdict codes as a pairs x orders array."""
    return pairs[[f"v_{judge}_{o}" for o in cv.ORDERS]].to_numpy()


def class_shares(p: pd.DataFrame) -> dict[str, JSON]:
    """Return each class's count and Wilson share, and bounds on the Reversed share over the Missing pairs."""
    n = len(p)
    out: dict[str, JSON] = {"pairs": n, **{cls: agreement.share(p.cls == cls) for cls in cv.CLASSES}}
    out["Contested or Missing"] = agreement.share(p.cls.isin([cv.CONTESTED, cv.MISSING]))
    # A Missing pair none of whose valid verdicts is C could still be Reversed.
    could, k = int(((p.cls == cv.MISSING) & (p[cv.VERDICT_COLUMNS] != C).all(axis=1)).sum()), out[cv.REVERSED]["k"]
    lower, upper = (k / n, (k + could) / n) if n else (None, None)
    out["reversed_bounds"] = {"missing_could_be_reversed": could, "lower": lower, "upper": upper}
    return out


def reversal_difference(a: dict[str, JSON], b: dict[str, JSON]) -> dict[str, JSON]:
    """Return the Reversed share of ``a`` minus ``b`` with Newcombe's 95% interval and bounds over Missing pairs."""
    d: dict[str, JSON] = agreement.newcombe_difference(*(x[cv.REVERSED][q] for x in (a, b) for q in ("k", "n")))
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
    v = {j: judge_verdicts(pairs, j) for j in cv.JUDGES}
    per_judge: dict[str, JSON] = {}
    for j, (o1, o2) in ((j, x.T) for j, x in v.items()):
        # Slot A holds the UF-chosen answer in o1 and the UF-rejected answer in o2.
        slot_a, valid = np.concatenate([o1 == C, o2 == R]), np.concatenate([o1 != X, o2 != X])
        consistent = agreement.share(o1 == o2, (o1 != X) & (o2 != X))
        per_judge[j] = {"order_consistency": consistent, "share_A": agreement.share(slot_a, valid)}
    between = {f"{a}~{b}": agreement.share(v[a] == v[b], (v[a] != X) & (v[b] != X)) for a, b in combinations(v, 2)}
    by_order = np.concatenate([pairs[[f"v_{j}_{o}" for j in cv.JUDGES]].to_numpy() for o in cv.ORDERS])
    return {
        "per_judge": per_judge,
        "pairwise_agreement": between,
        "three_judges": agreement.agreement_summary(agreement.count_matrix(by_order, (C, R))),
        "six_runs": agreement.agreement_summary(agreement.count_matrix(pairs[cv.VERDICT_COLUMNS].to_numpy(), (C, R))),
    }


def length_baseline(pairs: pd.DataFrame) -> dict[str, JSON]:
    """Return, on pairs of unequal length, how often each class and each judge sides with the longer answer."""
    out: dict[str, JSON] = {}
    for name in ("all", "nontie"):
        p = pairs[pairs.tie.isin(TIE_SUBSETS[name]) & (pairs.lc != pairs.lr)]
        rej_longer, rev, conf = (p.lr > p.lc).to_numpy(), (p.cls == cv.REVERSED).to_numpy(), (p.cls == cv.CONFIRMED)
        longer = np.tile(np.where(rej_longer, R, C), len(cv.ORDERS))
        verdicts = {j: judge_verdicts(p, j).T.ravel() for j in cv.JUDGES}
        out[name] = {
            "pairs": len(p),
            "reversed_rejected_longer": agreement.share(rej_longer, rev),
            "base_rejected_longer": agreement.share(rej_longer),
            "confirmed_chosen_longer": agreement.share(~rej_longer, conf),
            "judge_backs_uf_label": {j: agreement.share(v == C, v != X) for j, v in verdicts.items()},
            "judge_picks_longer": {j: agreement.share(v == longer, v != X) for j, v in verdicts.items()},
        }
    return out


def final_code_counts(requests: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Return the number of requests per judge, part and final code (NOT_SENT when there is no final record)."""
    part = requests.item_key.map(dict(zip(items.item_key, items.part, strict=True))).rename("part")
    t = pd.crosstab([requests.judge, part], requests.code)
    return t.reindex(columns=list(cv.FINAL_CODES), fill_value=0).reset_index()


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
    build_requests.write_json(path, value)


def score_run(run_dir: Path, results: Path) -> bool:
    """Write ``pairs.csv`` to the run and the census results to ``results``; return whether the census is complete."""
    items, requests = cv.load_items(run_dir), cv.load_requests(run_dir)
    pairs = cv.pair_table(items, requests)
    h50_reversed = (pairs.part == H50) & (pairs.cls == cv.REVERSED)
    pairs["flip"] = (h50_reversed & (config.FLIP_TIES | (pairs.tie == 0))).astype(int)
    census = census_record(run_dir, requests)
    write_result(run_dir / "pairs.csv", pairs)
    flips = pairs[pairs.flip == 1][["prompt_id", "tie"]].sort_values("prompt_id")
    ties = pairs[h50_reversed & (pairs.tie == 1)]
    scopes = {"all": pairs, **{part: pairs[pairs.part == part] for part in config.CENSUS_PARTS}}
    name, stale = ("flips.csv", "flips_INCOMPLETE.csv") if census["complete"] else ("flips_INCOMPLETE.csv", "flips.csv")
    outputs = {
        "q1.json": {"census": census, "flip_ties": config.FLIP_TIES, "flips": len(flips), "q1": q1_table(pairs)},
        name: flips,
        "reversed_ties.csv": ties[["prompt_id", "flip"]].sort_values("prompt_id"),
        "agreement.json": {"coding": CODING, **{k: judge_agreement(p) for k, p in scopes.items()}},
        "length_baseline.json": {k: length_baseline(p) for k, p in scopes.items() if k != "all"},
        "final_codes.csv": final_code_counts(requests, items),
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
        cv.check_census_build(run_dir)
        audit_labels.read_labelled_audit(config.RUNS / config.AUDIT_RUN, run_dir)
        complete = score_run(run_dir, config.RESULTS)
    except ValueError as e:
        sys.exit(f"score_census: {e}")
    if not complete:
        sys.exit(f"score_census: {run_dir.name} has open requests (q1.json); wrote flips_INCOMPLETE.csv, not flips.csv")
    print(f"score_census: {run_dir.name} is complete; results in {config.RESULTS}")


if __name__ == "__main__":
    main()
