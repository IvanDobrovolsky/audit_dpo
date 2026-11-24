"""Score the judge panel from its raw logs: pair classes, Q1, agreement and the flip list."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd

from . import agreement, openrouter, parse, prompts, sampling
from .hashspec import JSON
from .panel import DROPPED

C, R, X = "C", "R", "X"  # prefers UF-chosen, prefers UF-rejected, no valid verdict
REVERSED, CONFIRMED, CONTESTED, MISSING = "Reversed", "Confirmed", "Contested", "Missing"
CLASSES = (REVERSED, CONFIRMED, CONTESTED, MISSING)
NOT_UNANIMOUS = "Contested or Missing"
NOT_SENT = "NOT_SENT"
MAIN = "pairwise_main"
CODING_VALUE = "value = C (prefers the UF-chosen response) or R (prefers the UF-rejected response)"
CODING_STATS = (
    "a missing or invalid verdict is a missing value; Fleiss' kappa uses the units with the most values "
    "(n_complete_units); Krippendorff's alpha (nominal) and Gwet's AC1 use every unit with at least two values"
)


def load_items(run_dir: Path) -> pd.DataFrame:
    """Load the run's item table (``items.csv``)."""
    return pd.read_csv(
        Path(run_dir) / "items.csv",
        dtype={"item_key": str, "prompt_id": str, "part": str, "source": str, "regime": str},
    )


def load_requests(run_dir: Path) -> pd.DataFrame:
    """Load the run's text-free request rows (``requests.jsonl``)."""
    cols = ["request_key", "judge", "prompt_id", "replicate", "item_key", "order"]
    rows = ({k: r[k] for k in cols} for r in openrouter.iter_jsonl(Path(run_dir) / "requests.jsonl"))
    return pd.DataFrame.from_records(rows, columns=cols)


def code_verdicts(letter: pd.Series, order: pd.Series) -> np.ndarray:
    """Return C, R or X for each letter and answer order; a missing letter is X."""
    has = letter.notna().to_numpy()
    chosen_letter = np.where(order.to_numpy() == "o1", "A", "B")
    return np.where(~has, X, np.where(letter.to_numpy() == chosen_letter, C, R))


class LogSummary(TypedDict):
    """Summary of a run's raw log."""

    requests: int
    final_records: int
    not_sent: int
    open: int  # no final record, or a final HALT or API_ERROR (sent again on resume)
    open_by_code: dict[str, int]
    records_not_in_requests: int
    first_call_utc: str | None
    last_call_utc: str | None


def load_verdicts(run_dir: Path) -> tuple[pd.DataFrame, LogSummary]:
    """Return every request of a run with its ``parse_code``, ``letter`` and verdict code ``v``, and a log summary.

    Args:
        run_dir: A run folder with ``requests.jsonl`` and, once calls were made, ``raw.jsonl``.
    """
    req = load_requests(run_dir)
    final = openrouter.final_records(Path(run_dir) / "raw.jsonl", fields=("parse_code", "verdict", "t_end_utc"))
    known = set(req.request_key)
    unknown = sum(1 for k in final if k not in known)
    code = req.request_key.map(lambda k: final[k]["parse_code"] if k in final else NOT_SENT)
    letter = req.request_key.map(
        lambda k: final[k]["verdict"] if k in final and final[k]["parse_code"] in parse.VALID_CODES else None
    )
    out = req.assign(parse_code=code.to_numpy(), letter=letter.to_numpy())
    out["v"] = code_verdicts(out.letter, out.order)
    times = sorted(r["t_end_utc"] for r in final.values() if r.get("t_end_utc"))
    is_open = out.parse_code.isin([NOT_SENT, *openrouter.RESENDABLE_CODES])
    info: LogSummary = {
        "requests": len(req),
        "final_records": len(final) - unknown,
        "not_sent": int((out.parse_code == NOT_SENT).sum()),
        "open": int(is_open.sum()),
        "open_by_code": dict(sorted(Counter(out.parse_code[is_open]).items())),
        "records_not_in_requests": unknown,
        "first_call_utc": times[0] if times else None,
        "last_call_utc": times[-1] if times else None,
    }
    return out, info


def blocking_open(info: LogSummary, accept_api_errors: bool) -> int:
    """Return the number of open requests that block completion; API_ERROR finals do not count if accepted."""
    by_code = info["open_by_code"]
    return sum(n for code, n in by_code.items() if not (accept_api_errors and code == parse.API_ERROR))


def verdict_columns(judge_ids: Sequence[str]) -> list[str]:
    """Return the wide-table column names ``<judge>_<order>``."""
    return [f"{j}_{o}" for j in judge_ids for o in prompts.ORDERS]


def wide(verdicts: pd.DataFrame, judge_ids: Sequence[str], prompt_id: str, replicate: int) -> pd.DataFrame:
    """Return verdict codes for one prompt and replicate, one row per item and one column per judge and order."""
    v = verdicts[(verdicts.prompt_id == prompt_id) & (verdicts.replicate == replicate)]
    t = v.assign(col=v.judge + "_" + v.order).pivot(index="item_key", columns="col", values="v")
    return t.reindex(columns=verdict_columns(judge_ids)).fillna(X)


def classify(codes: pd.DataFrame) -> pd.DataFrame:
    """Count C, R and X per row and classify it: Reversed (all R), Confirmed (all C), Missing (any X) or Contested."""
    a = codes.to_numpy()
    n = a.shape[1]
    n_c, n_r, n_x = (a == C).sum(axis=1), (a == R).sum(axis=1), (a == X).sum(axis=1)
    status = np.where(n_x > 0, MISSING, np.where(n_r == n, REVERSED, np.where(n_c == n, CONFIRMED, CONTESTED)))
    return pd.DataFrame({"n_C": n_c, "n_R": n_r, "n_X": n_x, "status": status}, index=codes.index)


def flip_eligible(pairs: pd.DataFrame, flip_ties: bool) -> pd.Series:
    """Return the pairs the flip rule may act on: H50, and not score ties unless ``flip_ties``."""
    return (pairs.part == DROPPED) & (bool(flip_ties) | ~pairs.tie.astype(bool))


def pair_table(
    items: pd.DataFrame,
    verdicts: pd.DataFrame,
    judge_ids: Sequence[str],
    flip_ties: bool,
    prompt_id: str = MAIN,
    replicate: int = 1,
) -> pd.DataFrame:
    """Return one row per item: item columns, verdict codes, counts, class and flip flag."""
    codes = wide(verdicts, judge_ids, prompt_id, replicate).reindex(items.item_key).fillna(X)
    cls = classify(codes)
    out = pd.concat([items.set_index("item_key"), codes, cls], axis=1).reset_index(names="item_key")
    out["flip"] = flip_eligible(out, flip_ties) & (out.status == REVERSED)
    return out


def flips(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return the Audit DPO flip list, sorted by prompt_id."""
    f = pairs[pairs.flip][["prompt_id", "uf_row", "tie"]]
    return f.sort_values("prompt_id").reset_index(drop=True)


def reversed_ties(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return the H50 score ties the panel reversed, sorted by prompt_id."""
    t = pairs[(pairs.part == DROPPED) & pairs.tie.astype(bool) & (pairs.status == REVERSED)]
    return t[["prompt_id", "uf_row", "flip"]].sort_values("prompt_id").reset_index(drop=True)


def _class_shares(p: pd.DataFrame) -> dict[str, JSON]:
    """Return each class's count and Wilson share, and bounds on the Reversed and Confirmed shares."""
    n = len(p)
    st = p.status
    out: dict[str, JSON] = {cls: agreement.wilson(int((st == cls).sum()), n) for cls in CLASSES}
    out[NOT_UNANIMOUS] = agreement.wilson(int(st.isin([CONTESTED, MISSING]).sum()), n)
    miss = st == MISSING
    # A Missing pair with no C verdict could still be Reversed; one with no R, Confirmed.
    could_r, could_c = int((miss & (p.n_C == 0)).sum()), int((miss & (p.n_R == 0)).sum())
    k_r, k_c = int((st == REVERSED).sum()), int((st == CONFIRMED).sum())
    out["reversed_bounds"] = {
        "missing_could_be_reversed": could_r,
        "lower": k_r / n if n else None,
        "upper": (k_r + could_r) / n if n else None,
    }
    out["confirmed_bounds"] = {
        "missing_could_be_confirmed": could_c,
        "lower": k_c / n if n else None,
        "upper": (k_c + could_c) / n if n else None,
    }
    return out


SUBSETS = ("all", "nontie", "ties")


def _subsets(p: pd.DataFrame) -> dict[str, pd.DataFrame]:
    tie = p.tie.astype(bool)
    return {"all": p, "nontie": p[~tie], "ties": p[tie]}


def q1_table(pairs: pd.DataFrame, parts: Sequence[str]) -> dict[str, JSON]:
    """Return the class shares per slice and the Reversed share of ``parts[0]`` minus ``parts[1]`` (Newcombe 95%)."""
    out: dict[str, JSON] = {
        "classes": [*CLASSES, NOT_UNANIMOUS],
        "subsets": {
            "all": "every pair of the slice",
            "nontie": "pairs that are not UF score ties",
            "ties": "UF score ties",
        },
        "parts": {},
    }
    for part in parts:
        subs = _subsets(pairs[pairs.part == part])
        out["parts"][part] = {"pairs": {k: len(v) for k, v in subs.items()}}
        out["parts"][part] |= {k: _class_shares(v) for k, v in subs.items()}
    if len(parts) == 2:
        a_part, b_part = (out["parts"][x] for x in parts)
        diff: dict[str, JSON] = {"what": f"Reversed share, {parts[0]} minus {parts[1]}"}
        for sub in ("all", "nontie"):
            a, b = a_part[sub][REVERSED], b_part[sub][REVERSED]
            d = agreement.difference(a["k"], a["n"], b["k"], b["n"])
            ab, bb = a_part[sub]["reversed_bounds"], b_part[sub]["reversed_bounds"]
            if d["diff"] is not None:
                d["bounds_for_missing"] = {"lower": ab["lower"] - bb["upper"], "upper": ab["upper"] - bb["lower"]}
            diff[sub] = d
        out["reversal_difference"] = diff
    return out


SPLITS = ("gap", "longer", "source", "regime", "aspects")


def split_levels(pairs: pd.DataFrame, gap_bins: Sequence[float]) -> pd.DataFrame:
    """Return each pair's level in every split of ``SPLITS``; positive gaps fall in (0, e1], ..., (ek, inf]."""
    gap = (pairs.score_chosen - pairs.score_rejected).to_numpy(dtype=float)
    edges = [0.0, *sorted({float(e) for e in gap_bins if float(e) > 0})]
    labels = [f"({lo:g}, {hi:g}]" for lo, hi in zip(edges, [*edges[1:], np.inf], strict=True)]
    binned = pd.cut(gap, [*edges, np.inf], labels=labels, right=True).astype(object)
    gap_level = np.where(gap == 0, "0 (tie)", np.where(gap < 0, "negative", binned))
    lc, lr = pairs.lc.to_numpy(), pairs.lr.to_numpy()
    longer = np.where(lc > lr, "UF-chosen longer", np.where(lr > lc, "UF-rejected longer", "same length"))
    ac, ar = pairs.aspects_chosen.to_numpy(dtype=float), pairs.aspects_rejected.to_numpy(dtype=float)
    known = ~(np.isnan(ac) | np.isnan(ar))
    aspects = np.where(
        ~known,
        "no rating",
        np.where(
            ac > ar, "aspects agree with the label", np.where(ar > ac, "aspects reverse the label", "aspects equal")
        ),
    )
    return pd.DataFrame(
        {
            "gap": gap_level,
            "longer": longer,
            "source": pairs.source.to_numpy(),
            "regime": pairs.regime.to_numpy(),
            "aspects": aspects,
        },
        index=pairs.index,
    )


def splits_table(pairs: pd.DataFrame, parts: Sequence[str], gap_bins: Sequence[float]) -> pd.DataFrame:
    """Return class counts and the Reversed share (Wilson 95%) per split level and slice, in long format."""
    levels = split_levels(pairs, gap_bins)
    rows = []
    for split in SPLITS:
        for part in parts:
            in_part = pairs.part == part
            for level in sorted(set(levels.loc[in_part, split])):
                p = pairs[in_part & (levels[split] == level)]
                counts = {cls: int((p.status == cls).sum()) for cls in CLASSES}
                w = agreement.wilson(counts[REVERSED], len(p))
                rows.append(
                    {
                        "split": split,
                        "part": part,
                        "level": level,
                        "pairs": len(p),
                        **counts,
                        "reversed_share": w["p"],
                        "reversed_lo": w["lo"],
                        "reversed_hi": w["hi"],
                    }
                )
    return pd.DataFrame(rows)


def _letters(codes: np.ndarray, order: str) -> np.ndarray:
    """Return the slot letter of each code in one order; '' for X."""
    if order == "o1":
        return np.where(codes == C, "A", np.where(codes == R, "B", ""))
    return np.where(codes == C, "B", np.where(codes == R, "A", ""))


def judge_agreement(pairs: pd.DataFrame, judge_ids: Sequence[str]) -> dict[str, JSON]:
    """Return each judge's position-bias check, pairwise agreement, and Fleiss, Krippendorff and Gwet across judges.

    Per judge, over pairs valid in both orders: ``order_consistency`` is the share picking the same response twice,
    ``same_letter_A`` and ``same_letter_B`` the shares giving the same slot letter twice.
    """
    per_judge = {}
    for j in judge_ids:
        o1, o2 = pairs[f"{j}_o1"].to_numpy(), pairs[f"{j}_o2"].to_numpy()
        both = (o1 != X) & (o2 != X)
        l1, l2 = _letters(o1, "o1"), _letters(o2, "o2")
        n_both = int(both.sum())
        letters = np.concatenate([l1[l1 != ""], l2[l2 != ""]])
        per_judge[j] = {
            "pairs_both_orders_valid": n_both,
            "order_consistency": agreement.wilson(int((both & (o1 == o2)).sum()), n_both),
            "same_letter_A": agreement.wilson(int((both & (l1 == "A") & (l2 == "A")).sum()), n_both),
            "same_letter_B": agreement.wilson(int((both & (l1 == "B") & (l2 == "B")).sum()), n_both),
            "share_A": agreement.wilson(int((letters == "A").sum()), len(letters)),
        }
    pairwise = {}
    for a, b in combinations(judge_ids, 2):
        va = np.concatenate([pairs[f"{a}_{o}"].to_numpy() for o in prompts.ORDERS])
        vb = np.concatenate([pairs[f"{b}_{o}"].to_numpy() for o in prompts.ORDERS])
        ok = (va != X) & (vb != X)
        pairwise[f"{a}~{b}"] = agreement.wilson(int((ok & (va == vb)).sum()), int(ok.sum()))
    units = [pairs[[f"{j}_{o}" for j in judge_ids]].to_numpy() for o in prompts.ORDERS]
    by_order = np.concatenate(units)
    runs = verdict_columns(judge_ids)
    coding = f"{CODING_VALUE}; {CODING_STATS}"
    return {
        "per_judge": per_judge,
        "pairwise_agreement": pairwise,
        "three_judges": {
            "coding": f"unit = one pair in one answer order; raters = the {len(judge_ids)} judges; {coding}",
            **agreement.agreement_summary(count_codes(by_order)),
        },
        "six_runs": {
            "coding": f"unit = one pair; raters = the {len(runs)} judge x order runs; {coding}",
            **agreement.agreement_summary(count_codes(pairs[runs].to_numpy())),
        },
    }


def count_codes(codes: np.ndarray) -> np.ndarray:
    """Return the units x [C, R] count matrix of a units x raters array of codes."""
    return np.stack([(codes == C).sum(axis=1), (codes == R).sum(axis=1)], axis=1)


def order_consistent(pairs: pd.DataFrame, judge: str) -> np.ndarray:
    """Return a judge's verdict where its two orders agree, else X."""
    o1, o2 = pairs[f"{judge}_o1"].to_numpy(), pairs[f"{judge}_o2"].to_numpy()
    return np.where((o1 == o2) & (o1 != X), o1, X)


def length_baseline(pairs: pd.DataFrame, judge_ids: Sequence[str]) -> dict[str, JSON]:
    """Return the pick-the-longer-answer baseline next to the panel's classes, on non-tie pairs of unequal length."""
    p = pairs[~pairs.tie.astype(bool) & (pairs.lc != pairs.lr)]
    rej_longer = (p.lr > p.lc).to_numpy()
    rev, conf = (p.status == REVERSED).to_numpy(), (p.status == CONFIRMED).to_numpy()
    out: dict[str, JSON] = {
        "pairs": len(p),
        "reversed_rejected_longer": agreement.wilson(int((rev & rej_longer).sum()), int(rev.sum())),
        "base_rejected_longer": agreement.wilson(int(rej_longer.sum()), len(p)),
        "confirmed_chosen_longer": agreement.wilson(int((conf & ~rej_longer).sum()), int(conf.sum())),
        "base_chosen_longer": agreement.wilson(int((~rej_longer).sum()), len(p)),
        "per_judge": {},
    }
    for j in judge_ids:
        v = np.concatenate([p[f"{j}_{o}"].to_numpy() for o in prompts.ORDERS])
        rl = np.concatenate([rej_longer, rej_longer])
        valid = v != X
        longer = ((v == R) & rl) | ((v == C) & ~rl)
        out["per_judge"][j] = {
            "agrees_with_uf": agreement.wilson(int((v == C).sum()), int(valid.sum())),
            "picks_longer": agreement.wilson(int((valid & longer).sum()), int(valid.sum())),
        }
    return out


def invalid_counts(verdicts: pd.DataFrame, items: pd.DataFrame) -> dict[str, dict[str, dict[str, int]]]:
    """Return the final parse codes per judge and slice (``NOT_SENT`` if no final record)."""
    part_of = dict(zip(items.item_key, items.part, strict=True))
    v = verdicts.assign(part=verdicts.item_key.map(part_of))
    out: dict[str, dict[str, dict[str, int]]] = {}
    for (judge, part), g in v.groupby(["judge", "part"], sort=True):
        out.setdefault(judge, {})[part] = dict(sorted(Counter(g.parse_code).items()))
    return out


class CensusScore(TypedDict):
    """Output of ``score_census``."""

    pairs: pd.DataFrame
    splits: pd.DataFrame
    summary: dict[str, JSON]


def score_census(
    items: pd.DataFrame,
    verdicts: pd.DataFrame,
    judge_ids: Sequence[str],
    parts: Sequence[str],
    flip_ties: bool,
    gap_bins: Sequence[float],
) -> CensusScore:
    """Return the census pair table, splits table and summary (Q1, agreement, length baseline, counts, flips)."""
    pairs = pair_table(items, verdicts, judge_ids, flip_ties)
    splits = splits_table(pairs, parts, gap_bins)
    summary: dict[str, JSON] = {
        "flip_rule": {
            "flip_ties": bool(flip_ties),
            "rule": f"{DROPPED} pairs whose {len(verdict_columns(judge_ids))} verdicts all prefer the UF-rejected "
            "response" + ("" if flip_ties else ", not UF score ties"),
        },
        "q1": q1_table(pairs, parts),
        "judge_agreement": {
            "all": judge_agreement(pairs, judge_ids),
            **{part: judge_agreement(pairs[pairs.part == part], judge_ids) for part in parts},
        },
        "length_baseline": {part: length_baseline(pairs[pairs.part == part], judge_ids) for part in parts},
        "invalid_counts": invalid_counts(verdicts, items),
        "splits_note": "report only; none of these splits changes a flip (splits.csv)",
        "flips": int(pairs.flip.sum()),
        "flips_that_are_ties": int((pairs.flip & pairs.tie.astype(bool)).sum()),
        "reversed_ties_h50": int(((pairs.part == DROPPED) & pairs.tie.astype(bool) & (pairs.status == REVERSED)).sum()),
        "collision_pairs": int(pairs.collision.astype(bool).sum()),
    }
    return {"pairs": pairs, "splits": splits, "summary": summary}


def draw_wording(
    pairs: pd.DataFrame, n_per_class: dict[str, int], purpose: str, flip_ties: bool
) -> tuple[pd.DataFrame, dict[str, dict[str, str | int]]]:
    """Draw the wording-check sample: per class, the first n flip-eligible pairs in hash order.

    Args:
        pairs: The census pair table.
        n_per_class: Pairs to draw per class (Reversed, Confirmed or Contested).
        purpose: Hash purpose; ``-<class>`` is appended.
        flip_ties: The census's tie setting.

    Returns:
        The drawn rows with ``census_status``, and per class the purpose, pool size and drawn counts.

    Raises:
        ValueError: On any other class.
    """
    pool = pairs[flip_eligible(pairs, flip_ties)]
    drawn: list[str] = []
    record: dict[str, dict[str, str | int]] = {}
    for cls, n in n_per_class.items():
        if cls not in (REVERSED, CONFIRMED, CONTESTED):
            raise ValueError(f"unknown class {cls!r}")
        keys = pool.item_key[pool.status == cls].tolist()
        take = min(int(n), len(keys))
        d = sampling.draw(keys, f"{purpose}-{cls}", take)
        drawn += d.primary
        record[cls] = {"purpose": d.purpose, "pool": d.pool_size, "requested": int(n), "drawn": take}
    rows = pairs.set_index("item_key").loc[drawn].reset_index()
    return rows.rename(columns={"status": "census_status"}), record


def wording_table(
    sample: pd.DataFrame,
    wording_verdicts: pd.DataFrame,
    census_verdicts: pd.DataFrame,
    judge_ids: Sequence[str],
    runs: dict[str, tuple[str, int]],
) -> dict[str, JSON]:
    """Return, per census class, how often a pair keeps its class under each wording and under a rerun.

    Args:
        sample: The wording run's items with ``census_status``.
        wording_verdicts: Verdicts of the wording run.
        census_verdicts: Verdicts of the census run.
        judge_ids: Judges.
        runs: Label -> (prompt_id, replicate) in the wording run; ``rerun`` is ``pairwise_main`` again.
    """
    keys = sample.item_key
    base = sample.census_status.to_numpy()
    codes = {"census": wide(census_verdicts, judge_ids, MAIN, 1).reindex(keys).fillna(X)}
    for label, (prompt_id, rep) in runs.items():
        codes[label] = wide(wording_verdicts, judge_ids, prompt_id, rep).reindex(keys).fillna(X)
    status = {label: classify(c).status.to_numpy() for label, c in codes.items() if label != "census"}
    rewordings = [k for k in runs if k != "rerun"]
    groups = {f"census~{k}": ["census", k] for k in runs} | {"rerun~rewordings": ["rerun", *rewordings]}
    out: dict[str, JSON] = {"runs": {k: list(v) for k, v in runs.items()}, "groups": groups, "classes": {}}
    for cls in (REVERSED, CONFIRMED, CONTESTED, "all"):
        mask = np.ones(len(keys), bool) if cls == "all" else (base == cls)
        n = int(mask.sum())
        block: dict[str, JSON] = {"n": n, "runs": {}, "vs_rerun": {}, "agreement": {}}
        kept = {label: (s == base)[mask] for label, s in status.items()}
        for label, s in status.items():
            block["runs"][label] = {
                "keeps_class": agreement.wilson(int(kept[label].sum()), n),
                "classes": dict(Counter(s[mask])),
            }
        for label in rewordings:
            if "rerun" not in kept:
                break
            a, b = kept[label], kept["rerun"]
            block["vs_rerun"][label] = agreement.paired_difference(
                int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()), int((~a & ~b).sum())
            )
        for gname, labels in groups.items():
            stacked = np.stack([codes[lab].to_numpy()[mask] for lab in labels], axis=-1)  # pairs x verdicts x runs
            counts = count_codes(stacked.reshape(-1, len(labels)))
            g: dict[str, JSON] = {"raters": labels, "gwet_ac1": agreement.gwet_ac1(counts)}
            if cls == "all":
                g["krippendorff_alpha"] = agreement.krippendorff_alpha_nominal(counts)
            block["agreement"][gname] = g
        out["classes"][cls] = block
    drawn = ", ".join(f"{cls} {int((base == cls).sum())}" for cls in (REVERSED, CONFIRMED, CONTESTED))
    out["coding"] = (
        f"class kept = the pair's class under that run equals its census class (Reversed and Confirmed: all "
        f"{len(verdict_columns(judge_ids))} verdicts agree again; Contested: still contested; any missing verdict "
        "makes the pair Missing, so not kept). Difference = share kept under the rewording minus share kept under "
        "the rerun, on the same pairs. Agreement: unit = one pair x judge x order; raters = the runs named; value = "
        "C or R. Each class was drawn on its census verdicts, so alpha is reported on all pairs only, where the "
        f"classes are mixed as drawn ({drawn}), not in their census shares"
    )
    return out
