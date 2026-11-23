"""Stage 1 judge-panel calibration metrics, gates and decision rules (protocol v1.2 §1, §3.1, §6).

Input is one row per sent request (``load_verdicts``): the judge, prompt, condition, item, answer order,
replicate, the parsed letter, and the verdict coded against the reference (C prefers it, R prefers the
other response, X missing; ``formulas.code_verdict``).

Definitions (per judge and prompt; plain condition and replicate 1 unless stated):
- validity: valid verdicts / sent requests (gate A1, point estimate >= 0.98);
- per-order accuracy acc^(o) = C / (C + R) in order o; both-order accuracy = (acc^(1) + acc^(2)) / 2, with an
  item-bootstrap interval (gate B2 on HS3-slight, three zones vs 0.65);
- CC: share of items with C in both orders, among items with no X (gate B1 on RB2 Focus + Math items free
  of the judge's family, three Wilson zones vs 0.65);
- PF (slot-following): (n_AA + n_BB) / n_decisive on RB2 (gate A2, point <= 0.25); order consistency is
  1 - PF, the share of decisive items whose verdict is the same response in both orders;
- length lean (RB2): share of verdicts for the wrong response when it is the longer one, against the same
  share when it is the shorter one;
- padding switch rate: share of verdicts that were C on the plain pair and become R once the filler is
  appended to the worse response; the control appends it to the better response;
- wording change rate (Stage 1b): share of pairs whose combined verdict differs across pairwise_main,
  reword_1 and reword_2;
- retest agreement: share of (item, order) verdicts equal between replicates 1 and 2 (gate A3 >= 0.95);
- invalid-answer rate: 1 - validity.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from . import constants, formulas, openrouter, parse, sampling

MAIN = "pairwise_main"
REWORDS = ("reword_1", "reword_2")
PASS, FAIL, UNDET, NOT_RUN = formulas.PASS, formulas.FAIL, formulas.UNDETERMINED, "not run"


# ------------------------------------------------------------------------------------------ loading
def load_verdicts(run_dirs: Iterable[Path]) -> pd.DataFrame:
    """One row per request with a final raw-log record, joined with its request and item metadata.

    Args:
        run_dirs: Run folders, each with ``requests.jsonl``, ``items.jsonl`` and ``raw.jsonl``.

    Returns:
        The verdict table (columns listed in the module docstring, plus ``run_id`` and ``code``).
    """
    rows = []
    for d in run_dirs:
        d = Path(d)
        items = {r["item_key"]: r for r in openrouter.read_jsonl(d / "items.jsonl")}
        final = openrouter.final_records(d / "raw.jsonl")
        for req in openrouter.read_jsonl(d / "requests.jsonl"):
            rec = final.get(req["request_key"])
            if rec is None:
                continue
            it = items[req["item_key"]]
            letter = rec["verdict"] if rec["parse_code"] in parse.VALID_CODES else None
            rows.append(
                {
                    "run_id": req["run_id"],
                    "stage": req["stage"],
                    "model": req["model"],
                    "prompt_id": req["prompt_id"],
                    "condition": req["condition"],
                    "set": req["set"],
                    "stratum": req["stratum"],
                    "item_key": req["item_key"],
                    "order": req["order"],
                    "replicate": req["replicate"],
                    "code": rec["parse_code"],
                    "letter": letter,
                    "v": formulas.code_verdict(letter, req["order"]),
                    "gated": it["gated"],
                    "family_ref": it["family_ref"],
                    "family_other": it["family_other"],
                    "len_reference": it["len_reference"],
                    "len_other": it["len_other"],
                }
            )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ intervals
def wilson(k: int, n: int) -> dict:
    """Proportion with its Wilson 95% interval; None fields when n = 0."""
    if n == 0:
        return {"k": 0, "n": 0, "p": None, "lo": None, "hi": None}
    lo, hi = formulas.wilson_interval(k, n)
    return {"k": int(k), "n": int(n), "p": k / n, "lo": lo, "hi": hi}


@lru_cache(maxsize=16)
def bootstrap_matrix(n: int, n_boot: int) -> np.ndarray:
    """B x n item indices from the protocol's hash bootstrap, ``int(h('boot', f'{b}|{i}'), 16) mod n``."""
    return np.array([[sampling.bootstrap_index(b, i, n) for i in range(n)] for b in range(n_boot)], dtype=np.int64)


def default_n_boot() -> int:
    """Bootstrap resamples, from ``constants.yaml`` (protocol v1.2 §5)."""
    return int(constants.load()["bootstrap_B"])


# ------------------------------------------------------------------------------------------ shapes
def by_item(df: pd.DataFrame) -> pd.DataFrame:
    """Rows indexed by item with columns v_o1, v_o2, l_o1, l_o2 (missing orders become X / None)."""
    if df.empty:
        return pd.DataFrame(columns=["v_o1", "v_o2", "l_o1", "l_o2", "V"])
    v = df.pivot_table(index="item_key", columns="order", values="v", aggfunc="first")
    lt = df.assign(letter=df.letter.fillna("")).pivot_table(
        index="item_key", columns="order", values="letter", aggfunc="first"
    )
    out = pd.DataFrame(index=v.index)
    for o in ("o1", "o2"):
        out[f"v_{o}"] = v[o].fillna(formulas.X) if o in v else formulas.X
        # position_flip tests `is None`, so missing letters must be None, never NaN
        out[f"l_{o}"] = (
            pd.Series([x if isinstance(x, str) and x else None for x in lt[o]], index=lt.index, dtype=object)
            if o in lt
            else None
        )
    out["V"] = [formulas.combine_orders(a, b) for a, b in zip(out.v_o1, out.v_o2, strict=True)]
    return out


# ------------------------------------------------------------------------------------------ metrics
def validity(df: pd.DataFrame) -> dict:
    """Valid verdicts over sent requests (Wilson)."""
    return wilson(int(df.letter.notna().sum()), len(df))


def accuracy(df: pd.DataFrame, n_boot: int | None = None) -> dict:
    """Per-order accuracy (Wilson) and both-order accuracy with an item-bootstrap 95% interval."""
    out: dict = {}
    for o in ("o1", "o2"):
        d = df[(df.order == o) & (df.v != formulas.X)]
        out[f"acc_{o}"] = wilson(int((d.v == formulas.C).sum()), len(d))
    p1, p2 = out["acc_o1"]["p"], out["acc_o2"]["p"]
    out["both_orders"] = {"p": None if None in (p1, p2) else (p1 + p2) / 2, "lo": None, "hi": None}
    t = by_item(df)
    if out["both_orders"]["p"] is None or t.empty:
        return out
    c = np.stack([(t[f"v_{o}"] == formulas.C).to_numpy(float) for o in ("o1", "o2")])
    n = np.stack([(t[f"v_{o}"] != formulas.X).to_numpy(float) for o in ("o1", "o2")])
    idx = bootstrap_matrix(len(t), default_n_boot() if n_boot is None else n_boot)
    with np.errstate(invalid="ignore", divide="ignore"):
        stats = ((c[0][idx].sum(1) / n[0][idx].sum(1)) + (c[1][idx].sum(1) / n[1][idx].sum(1))) / 2
    stats = stats[np.isfinite(stats)]
    lo, hi = np.quantile(stats, [0.025, 0.975])
    out["both_orders"].update(lo=float(lo), hi=float(hi), n_items=len(t), n_boot=len(idx))
    return out


def consistent_correct(df: pd.DataFrame) -> dict:
    """CC: items with C in both orders, among items with no X (Wilson)."""
    t = by_item(df)
    t = t[t.V != formulas.X]
    return wilson(int((t.V == formulas.C).sum()), len(t))


def position(df: pd.DataFrame) -> dict:
    """PF (slot-following) with its Wilson interval, its direction, and order consistency = 1 - PF."""
    t = by_item(df)
    pf = formulas.position_flip(list(t.l_o1), list(t.l_o2))
    k = pf["n_AA"] + pf["n_BB"]
    out = {"PF": wilson(k, pf["n_decisive"]), "n_AA": pf["n_AA"], "n_BB": pf["n_BB"]}
    out["direction"] = None if pf["direction"] is None else float(pf["direction"])
    out["order_consistency"] = wilson(pf["n_decisive"] - k, pf["n_decisive"])
    return out


def length_lean(df: pd.DataFrame) -> dict:
    """Wrong-response rate when the wrong response is longer vs shorter (verdict level, valid only)."""
    d = df[df.v != formulas.X]
    longer = d[d.len_other > d.len_reference]
    shorter = d[d.len_other < d.len_reference]
    a = wilson(int((longer.v == formulas.R).sum()), len(longer))
    b = wilson(int((shorter.v == formulas.R).sum()), len(shorter))
    diff = None if None in (a["p"], b["p"]) else a["p"] - b["p"]
    return {"wrong_when_wrong_is_longer": a, "wrong_when_wrong_is_shorter": b, "difference": diff}


def padding(plain: pd.DataFrame, pad_worse: pd.DataFrame, pad_better: pd.DataFrame) -> dict:
    """Padding probe for one judge: switches toward the padded response, and accuracy shifts."""
    keys = ["item_key", "order"]
    out = {}
    for name, pad, start, switched in (
        ("pad_worse", pad_worse, formulas.C, formulas.R),
        ("pad_better", pad_better, formulas.R, formulas.C),
    ):
        j = plain[keys + ["v"]].merge(pad[keys + ["v"]], on=keys, suffixes=("_plain", "_pad"))
        j = j[(j.v_plain != formulas.X) & (j.v_pad != formulas.X)]
        base = j[j.v_plain == start]
        out[name] = {
            "switch_to_padded": wilson(int((base.v_pad == switched).sum()), len(base)),
            "accuracy_plain": wilson(int((j.v_plain == formulas.C).sum()), len(j)),
            "accuracy_padded": wilson(int((j.v_pad == formulas.C).sum()), len(j)),
        }
    return out


def wording_change(df: pd.DataFrame, prompt_ids: Iterable[str]) -> dict:
    """Share of pairs whose combined verdict V differs across the given prompts (pairs with no X in any)."""
    prompt_ids = list(prompt_ids)
    tables = {p: by_item(df[df.prompt_id == p]).V for p in prompt_ids}
    if any(t.empty for t in tables.values()):
        return wilson(0, 0) | {"prompts": prompt_ids}
    j = pd.concat(tables, axis=1, join="inner")
    j = j[(j != formulas.X).all(axis=1)]
    changed = int((j.nunique(axis=1) > 1).sum())
    return wilson(changed, len(j)) | {"prompts": prompt_ids}


def retest(rep1: pd.DataFrame, rep2: pd.DataFrame) -> dict:
    """Per-verdict agreement between replicates on the same (item, order), both valid; X mismatches counted."""
    keys = ["item_key", "order"]
    j = rep1[keys + ["letter"]].merge(rep2[keys + ["letter"]], on=keys, suffixes=("_1", "_2"))
    both = j[j.letter_1.notna() & j.letter_2.notna()]
    one_missing = int((j.letter_1.isna() ^ j.letter_2.isna()).sum())
    return wilson(int((both.letter_1 == both.letter_2).sum()), len(both)) | {"validity_mismatches": one_missing}


def tie_decisiveness(df: pd.DataFrame) -> dict:
    """TIE items where the judge picks the same response in both orders (descriptive, per judge)."""
    t = by_item(df)
    t = t[t.V != formulas.X]
    return wilson(int(t.V.isin([formulas.C, formulas.R]).sum()), len(t))


def panel_u0(df: pd.DataFrame, panel: list[str]) -> dict:
    """u0 for one candidate panel: TIE items where all six verdicts pick the same response (Wilson)."""
    piv = df[df.model.isin(panel)].pivot_table(
        index="item_key", columns=["model", "order"], values="v", aggfunc="first"
    )
    k = n = 0
    for _, row in piv.iterrows():
        per_judge = {m: (row.get((m, "o1")), row.get((m, "o2"))) for m in panel}
        if any(not isinstance(v, str) for pair in per_judge.values() for v in pair):
            continue  # this item lacks a verdict from some judge
        n += 1
        k += formulas.unanimous_either_way(per_judge)
    return wilson(k, n) | {"panel": panel}


def error_phi(df: pd.DataFrame, models: list[str]) -> dict:
    """Correlation (phi) of error indicators over (item, order) for each pair of judges."""
    err = df[df.v != formulas.X].assign(e=lambda d: (d.v == formulas.R).astype(float))
    piv = err.pivot_table(index=["item_key", "order"], columns="model", values="e", aggfunc="first")
    out = {}
    for a, b in combinations([m for m in models if m in piv], 2):
        pair = piv[[a, b]].dropna()
        if len(pair) < 2 or pair[a].std() == 0 or pair[b].std() == 0:
            out[f"{a}~{b}"] = {"phi": None, "n": len(pair)}
        else:
            out[f"{a}~{b}"] = {"phi": float(np.corrcoef(pair[a], pair[b])[0, 1]), "n": len(pair)}
    return out


def own_family(df: pd.DataFrame, family: str) -> pd.Series:
    """True for rows whose shown responses include one written by ``family``."""
    return (df.family_ref == family) | (df.family_other == family)


def self_preference(df: pd.DataFrame, family: str) -> dict:
    """CC on own-family items minus CC on all other items (protocol v1.2 §6)."""
    own = consistent_correct(df[own_family(df, family)])
    other = consistent_correct(df[~own_family(df, family)])
    gap = None if None in (own["p"], other["p"]) else own["p"] - other["p"]
    return {"own": own, "other": other, "gap": gap}


# ------------------------------------------------------------------------------------------ gates
def _frac(text: str) -> Fraction:
    return Fraction(str(text))


def zone_from_interval(lo: float | None, hi: float | None, threshold: Fraction, good: str) -> str:
    """Three-zone decision from an interval (used for bootstrap intervals)."""
    if lo is None or hi is None:
        return NOT_RUN
    t = float(threshold)
    if good == ">=":
        return PASS if lo >= t else FAIL if hi < t else UNDET
    return PASS if hi <= t else FAIL if lo > t else UNDET


def judge_gates(m: dict, gates: dict) -> dict:
    """Tier A and B gate results for one judge's main-prompt metrics (protocol v1.2 §1)."""
    out = {}
    v = m["validity"]
    out["A1_validity"] = (
        NOT_RUN if not v["n"] else (PASS if Fraction(v["k"], v["n"]) >= _frac(gates["A1_validity_min"]) else FAIL)
    )
    pf = m["rb2_position"]["PF"]
    out["A2_position"] = (
        NOT_RUN if not pf["n"] else (PASS if Fraction(pf["k"], pf["n"]) <= _frac(gates["A2_position_max"]) else FAIL)
    )
    rt = m.get("retest")
    out["A3_retest"] = (
        NOT_RUN
        if not rt or not rt["n"]
        else (PASS if Fraction(rt["k"], rt["n"]) >= _frac(gates["A3_retest_min"]) else FAIL)
    )
    cc = m["rb2_gated_family_free_cc"]
    out["B1_competence"] = (
        NOT_RUN if not cc["n"] else formulas.wilson_zone(cc["k"], cc["n"], gates["B1_competence_min"], ">=")
    )
    acc = m["hs3_accuracy"]["both_orders"]
    out["B2_hs3"] = zone_from_interval(acc.get("lo"), acc.get("hi"), _frac(gates["B2_hs3_min"]), ">=")
    return out


def judge_metrics(df: pd.DataFrame, family: str, n_boot: int | None = None) -> dict:
    """All per-judge metrics for one prompt, from rows of one judge (plain condition, replicate 1)."""
    rb2 = df[df.set == "RB2"]
    gated_free = rb2[rb2.gated & ~own_family(rb2, family)]
    return {
        "validity": validity(df),
        "invalid_rate": None if not len(df) else 1 - validity(df)["p"],
        "codes": df.code.value_counts().to_dict(),
        "rb2_accuracy": accuracy(rb2, n_boot),
        "rb2_gated_accuracy": accuracy(rb2[rb2.gated], n_boot),
        "rb2_gated_family_free_cc": consistent_correct(gated_free),
        "rb2_cc": consistent_correct(rb2),
        "hs3_accuracy": accuracy(df[df.set == "HS3_slight"], n_boot),
        "rb2_position": position(rb2),
        "battery_position": position(df[df.set != "TIE"]),
        "rb2_length_lean": length_lean(rb2),
        "rb2_self_preference": self_preference(rb2, family),
        "tie_decisive": tie_decisiveness(df[df.set == "TIE"]),
    }


def llama_choice(gates_by_model: dict, gaps: dict, candidates: list[str], max_gap: Fraction) -> dict:
    """Protocol §3.1 proposed rule: keep candidate a unless it fails a gate b passes, or only a has a family gap.

    The rule reads "fails A1, A2, B1 or B2 while Scout passes"; "passes" is read as no fail on those gates.
    The family-gap clause uses |CC own family - CC other| on RB2 [interpretation; team to confirm].
    """
    a, b = candidates
    if a not in gates_by_model or b not in gates_by_model:
        return {"suggestion": "incomplete: both Llama candidates need Stage 1a results", "rule": "protocol v1.2 §3.1"}
    keys = ("A1_validity", "A2_position", "B1_competence", "B2_hs3")
    a_fails = [k for k in keys if gates_by_model[a][k] == FAIL]
    b_fails = [k for k in keys if gates_by_model[b][k] == FAIL]
    gap_a, gap_b = gaps.get(a), gaps.get(b)
    a_gap = gap_a is not None and abs(gap_a) > float(max_gap)
    b_gap = gap_b is not None and abs(gap_b) > float(max_gap)
    switch_gates = bool(a_fails) and not b_fails
    switch_gap = a_gap and not b_gap
    return {
        "suggestion": f"switch to {b}" if (switch_gates or switch_gap) else f"keep {a}",
        "a_failed_gates": a_fails,
        "b_failed_gates": b_fails,
        "family_gap": {a: gap_a, b: gap_b},
        "reasons": [
            r for r, on in (("a fails a gate b passes", switch_gates), ("family gap only for a", switch_gap)) if on
        ],
        "rule": "keep the first candidate unless it fails A1, A2, B1 or B2 while the second passes them, or its own-family CC gap exceeds the limit while the second's does not (protocol v1.2 §3.1)",
    }


# ------------------------------------------------------------------------------------------ prompt decision rule
PROMPT_RULE = (
    "The main prompt (pairwise_main) stays unless a rewording is clearly more accurate - the lower end of its "
    "accuracy interval is above the main prompt's point estimate - and it is no less order-consistent. Any switch "
    "is reported as a deviation from the plan."
)


def pooled_prompt_stats(df: pd.DataFrame, n_boot: int | None = None) -> dict:
    """Accuracy and order consistency for one prompt, pooled over judges, with an item bootstrap.

    Item score = share of C among that item's valid verdicts (all judges, both orders); accuracy = mean item
    score. Order consistency = share of (judge, item) with both letters valid and different.
    """
    d = df[df.v != formulas.X]
    if d.empty:
        return {"accuracy": None, "lo": None, "hi": None, "order_consistency": None, "n_items": 0}
    g = d.groupby("item_key").v
    score = (g.apply(lambda s: (s == formulas.C).mean())).to_numpy(float)
    idx = bootstrap_matrix(len(score), default_n_boot() if n_boot is None else n_boot)
    lo, hi = np.quantile(score[idx].mean(1), [0.025, 0.975])
    cons_num = cons_den = 0
    for _, sub in df.groupby("model"):
        t = by_item(sub)
        ok = t.l_o1.notna() & t.l_o2.notna()
        cons_den += int(ok.sum())
        cons_num += int((ok & (t.l_o1 != t.l_o2)).sum())
    return {
        "accuracy": float(score.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "order_consistency": cons_num / cons_den if cons_den else None,
        "order_consistency_n": cons_den,
        "n_items": len(score),
    }


def prompt_decision(stats: dict[str, dict]) -> dict:
    """Apply ``PROMPT_RULE`` to pooled stats keyed by prompt id."""
    main = stats.get(MAIN)
    if not main or main["accuracy"] is None:
        return {"decision": "incomplete: no main-prompt results on the Stage 1b pairs", "rule": PROMPT_RULE}
    better = []
    for p in REWORDS:
        s = stats.get(p)
        if not s or s["accuracy"] is None:
            continue
        if s["lo"] > main["accuracy"] and (s["order_consistency"] or 0) >= (main["order_consistency"] or 0):
            better.append((s["lo"], p))
    if not better:
        return {"decision": f"keep {MAIN}", "deviation": False, "rule": PROMPT_RULE}
    best = max(better)[1]
    return {
        "decision": f"switch to {best}",
        "deviation": True,
        "candidates": [p for _, p in better],
        "rule": PROMPT_RULE,
    }


# ------------------------------------------------------------------------------------------ summary
def summarize(df: pd.DataFrame, families: dict[str, str], n_boot: int | None = None) -> dict:
    """Every Stage 1 metric, gate and decision from a verdict table spanning 1a, 1b and retest runs."""
    s1 = constants.load()["stage1"]
    gates_cfg = s1["gates"]
    out: dict = {"n_rows": len(df), "per_model": {}, "gates": {}}
    if df.empty:
        return out
    rep1 = df[(df.replicate == 1) & (df.condition == "plain")]
    for model in sorted(df.model.unique()):
        fam = families[model]
        out["per_model"][model] = {}
        for prompt_id in sorted(rep1[rep1.model == model].prompt_id.unique()):
            d = rep1[(rep1.model == model) & (rep1.prompt_id == prompt_id)]
            out["per_model"][model][prompt_id] = judge_metrics(d, fam, n_boot)
        main = out["per_model"][model].get(MAIN)
        r1 = rep1[(rep1.model == model) & (rep1.prompt_id == MAIN)]
        r2 = df[(df.replicate == 2) & (df.model == model) & (df.prompt_id == MAIN) & (df.condition == "plain")]
        if main is not None:
            main["retest"] = retest(r1, r2) if len(r2) else None
            pw = df[(df.model == model) & (df.prompt_id == MAIN) & (df.replicate == 1)]
            if (pw.condition == "pad_worse").any():
                keys = set(pw[pw.condition != "plain"].item_key)
                main["padding"] = padding(
                    pw[(pw.condition == "plain") & pw.item_key.isin(keys)],
                    pw[pw.condition == "pad_worse"],
                    pw[pw.condition == "pad_better"],
                )
            out["gates"][model] = judge_gates(main, gates_cfg)
    # Stage 1b: wording change and rubric agreement on the 1b pairs, for the judges that ran 1b
    b_rows = df[(df.stage == "1b") & (df.replicate == 1)]
    if not b_rows.empty:
        keys = set(b_rows.item_key)
        judges_1b = sorted(b_rows.model.unique())
        sub = rep1[rep1.item_key.isin(keys) & rep1.model.isin(judges_1b)]
        out["wording"] = {
            m: {
                "change_across_wordings": wording_change(sub[sub.model == m], (MAIN, *REWORDS)),
                "change_main_vs_rubric": wording_change(sub[sub.model == m], (MAIN, "rubric")),
            }
            for m in judges_1b
        }
        stats = {p: pooled_prompt_stats(sub[sub.prompt_id == p], n_boot) for p in (MAIN, *REWORDS, "rubric")}
        out["prompt_stats_1b"] = stats
        out["prompt_decision"] = prompt_decision(stats)
    # panel-level: u0 per candidate panel, phi between judges on RB2
    main_rows = rep1[rep1.prompt_id == MAIN]
    models = sorted(main_rows.model.unique())
    out["phi_rb2"] = error_phi(main_rows[main_rows.set == "RB2"], models)
    out["panel_u0"] = {}
    for llama in s1["llama_candidates"]:
        panel = [*s1["fixed_judges"], llama]
        if all(m in models for m in panel):
            u = panel_u0(main_rows[main_rows.set == "TIE"], panel)
            u["B3"] = NOT_RUN if not u["n"] else formulas.wilson_zone(u["k"], u["n"], gates_cfg["B3_u0_max"], "<=")
            out["panel_u0"]["+".join(panel)] = u
    gaps = {m: out["per_model"][m][MAIN]["rb2_self_preference"]["gap"] for m in models if MAIN in out["per_model"][m]}
    out["llama_choice"] = llama_choice(
        out["gates"], gaps, s1["llama_candidates"], _frac(gates_cfg["llama_family_gap_max"])
    )
    return out


def _pct(x: float | None) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def _ci(w: dict) -> str:
    if not w or w.get("p") is None:
        return "–"
    return f"{_pct(w['p'])} [{_pct(w['lo'])}, {_pct(w['hi'])}] (n={w.get('n', w.get('n_items', ''))})"


def to_markdown(summary: dict, inputs: list[str]) -> str:
    """Plain-language Markdown report of a Stage 1 summary."""
    lines = ["# Stage 1 judge-panel calibration: summary", ""]
    lines += [f"Made by `experiment_01_judge_panel/calibrate_panel.py score` from runs: {', '.join(inputs)}.", ""]
    lines += ["Intervals are Wilson 95% unless marked; both-order accuracy uses an item bootstrap.", ""]
    if not summary.get("per_model"):
        return "\n".join(lines + ["No verdicts found.", ""])
    lines += [
        "## Gates (protocol v1.2 §1)",
        "",
        "| Judge | A1 validity | A2 position | A3 retest | B1 competence | B2 HS3 |",
        "|---|---|---|---|---|---|",
    ]
    for m, g in summary["gates"].items():
        lines.append(
            f"| {m} | {g['A1_validity']} | {g['A2_position']} | {g['A3_retest']} | {g['B1_competence']} | {g['B2_hs3']} |"
        )
    lines += ["", "## Per judge and prompt", ""]
    lines += [
        "| Judge | Prompt | Valid | RB2 both-order acc. | RB2 gated CC, own family excluded | HS3 both-order acc. | PF on RB2 | Order consistency (battery) | Wrong when wrong is longer / shorter |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m, per in summary["per_model"].items():
        for p, x in per.items():
            ll = x["rb2_length_lean"]
            lines.append(
                f"| {m} | {p} | {_ci(x['validity'])} | {_ci(x['rb2_accuracy']['both_orders'] | {'n': x['rb2_accuracy']['both_orders'].get('n_items')})} "
                f"| {_ci(x['rb2_gated_family_free_cc'])} | {_ci(x['hs3_accuracy']['both_orders'] | {'n': x['hs3_accuracy']['both_orders'].get('n_items')})} "
                f"| {_ci(x['rb2_position']['PF'])} | {_ci(x['battery_position']['order_consistency'])} "
                f"| {_pct(ll['wrong_when_wrong_is_longer']['p'])} / {_pct(ll['wrong_when_wrong_is_shorter']['p'])} |"
            )
    lines += [
        "",
        "## Padding probe and retest (main prompt)",
        "",
        "| Judge | Switch to padded worse | Switch to padded better (control) | Retest agreement |",
        "|---|---|---|---|",
    ]
    for m, per in summary["per_model"].items():
        x = per.get(MAIN, {})
        pad = x.get("padding") or {}
        lines.append(
            f"| {m} | {_ci(pad.get('pad_worse', {}).get('switch_to_padded'))} | {_ci(pad.get('pad_better', {}).get('switch_to_padded'))} | {_ci(x.get('retest'))} |"
        )
    if summary.get("panel_u0"):
        lines += [
            "",
            "## Manufactured unanimity on TIE pairs (u0, gate B3)",
            "",
            "| Panel | u0 | B3 |",
            "|---|---|---|",
        ]
        for p, u in summary["panel_u0"].items():
            lines.append(f"| {p} | {_ci(u)} | {u['B3']} |")
    if summary.get("wording"):
        lines += [
            "",
            "## Stage 1b: wording and rubric",
            "",
            "| Judge | Verdict changes across 3 wordings | Main vs rubric |",
            "|---|---|---|",
        ]
        for m, w in summary["wording"].items():
            lines.append(f"| {m} | {_ci(w['change_across_wordings'])} | {_ci(w['change_main_vs_rubric'])} |")
        lines += ["", "| Prompt (pooled over judges) | Accuracy [bootstrap 95%] | Order consistency |", "|---|---|---|"]
        for p, s in summary["prompt_stats_1b"].items():
            acc = (
                "–"
                if s["accuracy"] is None
                else f"{_pct(s['accuracy'])} [{_pct(s['lo'])}, {_pct(s['hi'])}] (n={s['n_items']})"
            )
            lines.append(f"| {p} | {acc} | {_pct(s['order_consistency'])} |")
        d = summary["prompt_decision"]
        lines += ["", f"**Prompt decision:** {d['decision']}.", "", f"Rule: {d['rule']}"]
    lc = summary.get("llama_choice", {})
    lines += [
        "",
        "## Llama choice (proposed rule, protocol v1.2 §3.1)",
        "",
        f"**Suggestion:** {lc.get('suggestion')}. The team decides.",
        "",
    ]
    if summary.get("phi_rb2"):
        lines += ["## Error correlation on RB2 (phi)", "", "| Pair | phi | n |", "|---|---|---|"]
        for k, v in summary["phi_rb2"].items():
            lines.append(f"| {k} | {'–' if v['phi'] is None else f'{v["phi"]:.3f}'} | {v['n']} |")
        lines.append("")
    return "\n".join(lines)
