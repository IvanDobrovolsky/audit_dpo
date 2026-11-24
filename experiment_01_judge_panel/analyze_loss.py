"""Experiment 1 follow-up: does Selective DPO's difficulty score measure difficulty, or disagreement with the label?

Exploratory, $0, no API calls. Joins the panel verdicts in ``raw/panel_raw.jsonl.gz`` with the per-pair validation
losses that Selective DPO released for four model families (``data/gao_*.csv``; ``learning_order`` is the mean
loss). A mean loss above ln 2 means the mean held-out implicit-reward margin is negative, i.e. tilted toward the
UF-rejected response. The tests and their readout rules were fixed on 2026-10-12, before these results were seen:

T1  Loss gradient. Within the H20 non-tie sample, the panel's reversal rate by tertile of the Qwen2.5-7B mean loss
    (the score that defines H20), with a Cochran-Armitage trend test; plus the share of all H20 pairs whose mean
    loss exceeds ln 2. Supported if the reversal rate rises and the trend test gives p < 0.05.
T2  Length. Logistic regression of Reversed on standardized loss and standardized log(len rejected / len chosen).
    Survives if the loss odds ratio's 95% CI excludes 1.
T3  Other selectors. The T1 table and the loss odds ratio for the Gemma, Llama and Mistral orderings on the same
    pairs. Holds if the odds ratio is above 1 for all four.
T4  Ambiguity. The judge-contested share (a judge's two orders disagree, or the judges disagree) by loss tertile,
    and the AUROC of loss for contested vs not. Loss is blind to ambiguity if, for every selector, the AUROC lies
    in [0.40, 0.60] and the trend test gives p > 0.05.

Clarified after an independent review (same day; no verdict changes under any reading): T1's "rises" is coded as
z > 0, p < 0.05 and a higher top-tertile than bottom-tertile rate (the rates are also monotone); T2's CI must lie
above 1; T3 uses the unadjusted odds ratio (the length-adjusted one is also reported); T4 is a point-estimate rule,
not an equivalence test, and "contested" is mostly a judge's two orders disagreeing, so it measures judge
uncertainty, not ambiguity in general.

Added after the review, not pre-specified: Holm-adjusted p-values; CIs and split AUROCs for the contested proxy;
the UF score gap as a covariate; UF score ties across the full frame; panels without the same-family judge; the
size of the margin. These are reported in their own section.

Caveats: n = 195; the Experiment 1 items overlap the judge-panel calibration sample; a panel reversal is not yet a
verified label error (82% of reversals favour the longer response).

Usage (from the repo root):
    nice .venv/bin/python experiment_01_judge_panel/analyze_loss.py            # print
    nice .venv/bin/python experiment_01_judge_panel/analyze_loss.py --check    # compare with results/
    nice .venv/bin/python experiment_01_judge_panel/analyze_loss.py --write    # overwrite results/
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2_contingency, mannwhitneyu, norm, spearmanr

from audit_dpo import constants, frame
from audit_dpo.hashspec import file_sha256

HERE = Path(__file__).resolve().parent  # experiment_01_judge_panel/
ROOT = HERE  # raw/ and results/ live here
_spec = importlib.util.spec_from_file_location("run_panel", HERE / "run_panel.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

RAW = ROOT / "raw" / "panel_raw.jsonl.gz"
PANEL_METRICS = ROOT / "results" / "panel_metrics.json"
OUT_JSON = ROOT / "results" / "loss_vs_panel.json"
OUT_MD = ROOT / "results" / "loss_vs_panel.md"
SELECTORS = {
    "Qwen2.5-7B": "selector",
    "Gemma": "selector_gemma",
    "Llama": "selector_llama",
    "Mistral": "selector_mistral",
}
SAME_FAMILY_JUDGE = {"Llama": "J3", "Mistral": "J1"}  # selector family -> panel judge of the same family
JUDGES = ("J1", "J2", "J3")
LN2 = math.log(2)
Z = 1.959963984540054


def wilson(k: int, n: int) -> dict:
    if n == 0:
        return {"k": k, "n": n, "p": None, "lo": None, "hi": None}
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return {"k": k, "n": n, "p": p, "lo": max(0.0, c - h), "hi": min(1.0, c + h)}


def trend(k: list[int], n: list[int]) -> dict:
    """Two-sided Cochran-Armitage test for a linear trend in proportions over ordered groups.

    Groups get scores 1..m. The numerator is computed in integers, so an exactly flat pattern gives z = 0.
    """
    t = range(1, len(k) + 1)
    big_n, big_k = sum(n), sum(k)
    num = sum(ti * (ki * big_n - ni * big_k) for ti, ki, ni in zip(t, k, n, strict=True))
    pbar = big_k / big_n
    var = (
        pbar
        * (1 - pbar)
        * (
            sum(ni * ti * ti for ti, ni in zip(t, n, strict=True))
            - sum(ni * ti for ti, ni in zip(t, n, strict=True)) ** 2 / big_n
        )
    )
    z = num / (big_n * math.sqrt(var))
    return {"z": z, "p": 2 * norm.sf(abs(z))}


def auroc(pos: pd.Series, neg: pd.Series) -> dict:
    """P(score of a positive > score of a negative), Mann-Whitney p, and a Hanley-McNeil 95% CI."""
    n1, n0 = len(pos), len(neg)
    u = mannwhitneyu(pos, neg, alternative="two-sided")
    a = u.statistic / (n1 * n0)
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    se = math.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))
    return {"auroc": a, "lo": a - Z * se, "hi": a + Z * se, "p": u.pvalue, "n_pos": n1, "n_neg": n0}


def logit_or(df: pd.DataFrame, y: str, cols: list[str]) -> dict:
    """Odds ratio per standard deviation of each predictor, with Wald 95% CIs."""
    x = (df[cols] - df[cols].mean()) / df[cols].std(ddof=0)
    fit = sm.Logit(df[y].astype(float), sm.add_constant(x)).fit(disp=0)
    return {
        c: {
            "or": math.exp(fit.params[c]),
            "lo": math.exp(fit.params[c] - Z * fit.bse[c]),
            "hi": math.exp(fit.params[c] + Z * fit.bse[c]),
            "p": float(fit.pvalues[c]),
        }
        for c in cols
    }


def holm(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals, key=pvals.get)
    m, running, out = len(order), 0.0, {}
    for i, key in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[key]))
        out[key] = running
    return out


def panel_strata(judges: tuple[str, ...] = JUDGES) -> dict[str, str]:
    """Per UF item: Reversed, Confirmed, Contested or Missing under unanimity of ``judges``.

    Both presentation orders count; with all three judges this is the 6/6 rule of analyze_panel.py.
    """
    latest = {}
    for r in runner.read_jsonl(RAW):
        latest[r["request_key"]] = r  # the last logged attempt counts
    codes: dict[str, dict] = defaultdict(dict)
    for r in latest.values():
        if r["set"] != "UF":
            continue
        ref = "A" if r["order"] == "o1" else "B"  # o1 puts the UF-chosen response in slot A, o2 in slot B
        codes[r["item_key"]][(r["judge"], r["order"])] = (
            None if r["letter"] is None else ("C" if r["letter"] == ref else "R")
        )
    out = {}
    for key, d in codes.items():
        per_judge = set()
        for j in judges:
            a, b = d.get((j, "o1")), d.get((j, "o2"))
            per_judge.add("X" if a is None or b is None else (a if a == b else "S"))
        out[key] = (
            "Reversed"
            if per_judge == {"R"}
            else "Confirmed"
            if per_judge == {"C"}
            else "Missing"
            if "X" in per_judge
            else "Contested"
        )
    return out


def check_strata(strata: dict[str, str], items: dict[str, dict]) -> None:
    """The rebuilt strata must equal the archived panel metrics."""
    m = json.loads(PANEL_METRICS.read_text())
    for stratum in ("H20_nontie", "E20_nontie"):
        got = pd.Series([s for k, s in strata.items() if items[k]["stratum"] == stratum]).value_counts().to_dict()
        c = defaultdict(int, m[f"UF_{stratum}"]["counts"])  # zero counts are not stored
        want = {
            "Reversed": c["Reversed"],
            "Confirmed": c["Confirmed"],
            "Missing": c["AM_missing"],
            "Contested": c["AO_order_inconsistent"] + c["AJ_judges_disagree"],
        }
        assert {k: got.get(k, 0) for k in want} == want, (stratum, got, want)
    rev = {k for k, s in strata.items() if s == "Reversed" and items[k]["stratum"] == "H20_nontie"}
    assert rev == set(m["UF_H20_nontie"]["reversed_keys"]), "reversed set differs from panel_metrics.json"


def selector_files() -> dict[str, pd.DataFrame]:
    """Each selector file, checked against its pin: SHA-256, unique prompt_id, learning_order = mean loss."""
    out = {}
    for name, key in SELECTORS.items():
        pin = constants.load()["inputs"][key]
        path = constants.repo_path(pin["local"])
        assert file_sha256(path) == pin["sha256"], f"{name}: SHA-256 differs from audit_dpo/constants.yaml"
        sel = pd.read_csv(path)
        assert not sel.prompt_id.duplicated().any(), f"{name}: duplicated prompt_id"
        loss_cols = [c for c in sel.columns if c.startswith("loss_")]
        assert (sel[loss_cols].mean(axis=1) - sel.learning_order).abs().max() < 1e-12, (
            f"{name}: learning_order != mean loss"
        )
        out[name] = sel.set_index("prompt_id")
    return out


def full_frame(sels: dict[str, pd.DataFrame]) -> dict:
    """Full frame (N = 60,679): the negative-margin share by slice, the size of the margin, and UF score ties."""
    c = constants.load()["inputs"]
    fr = frame.build_frame(
        frame.load_uf(constants.repo_path(c["uf_binarized"]["local"])),
        frame.load_selector(constants.repo_path(c["selector"]["local"])),
    ).frame
    q = sels["Qwen2.5-7B"]
    loss_cols = [col for col in q.columns if col.startswith("loss_")]
    lo = fr.learning_order.astype(float)
    above = lo > LN2
    all_ckpt = (q.loc[fr.prompt_id, loss_cols] > LN2).all(axis=1).to_numpy()
    slices = {
        "all": np.ones(len(fr), bool),
        "E20": (fr.slice == "E20").to_numpy(),
        "H50": fr.in_h50.to_numpy(),
        "H20": (fr.slice == "H20").to_numpy(),
    }
    out = {
        "N": len(fr),
        "mean_loss_above_ln2": {s: wilson(int(above[m].sum()), int(m.sum())) for s, m in slices.items()},
        "all_checkpoints_above_ln2": {s: wilson(int(all_ckpt[m].sum()), int(m.sum())) for s, m in slices.items()},
        "median_implied_p_chosen": {s: math.exp(-float(lo[m].median())) for s, m in slices.items()},
    }
    dec = pd.qcut(lo, 10, labels=False) + 1
    tie = fr.tie.to_numpy()
    out["tie_share_by_qwen_loss_decile"] = [
        wilson(int(tie[dec == d].sum()), int((dec == d).sum())) for d in range(1, 11)
    ]
    out["auroc_loss_for_tie"] = {}
    for name, sel in sels.items():
        loss = sel.learning_order.reindex(fr.prompt_id).to_numpy()
        ok = ~np.isnan(loss)
        out["auroc_loss_for_tie"][name] = auroc(pd.Series(loss[ok & tie]), pd.Series(loss[ok & ~tie]))
    return out


def per_selector(d: pd.DataFrame, name: str) -> dict:
    x = d.assign(loss=d[name], tert=pd.qcut(d[name], 3, labels=[1, 2, 3]).astype(int))
    rows = []
    for t, g in x.groupby("tert"):
        rows.append(
            {
                "tertile": int(t),
                "n": len(g),
                "loss_min": float(g.loss.min()),
                "loss_max": float(g.loss.max()),
                "reversed": wilson(int(g.rev.sum()), len(g)),
                "confirmed": wilson(int(g.conf.sum()), len(g)),
                "contested": wilson(int(g.cont.sum()), len(g)),
            }
        )

    def k(col: str) -> list[int]:
        return [int(x[x.tert == t][col].sum()) for t in (1, 2, 3)]

    n = [int((x.tert == t).sum()) for t in (1, 2, 3)]
    rc = x[x.rev | x.conf]
    return {
        "share_loss_above_ln2": wilson(int((x.loss > LN2).sum()), len(x)),
        "tertiles": rows,
        "trend_reversed": trend(k("rev"), n),
        "trend_confirmed": trend(k("conf"), n),
        "trend_contested": trend(k("cont"), n),
        "auroc_reversed_vs_confirmed": auroc(rc[rc.rev].loss, rc[rc.conf].loss),
        "auroc_contested_vs_not": auroc(x[x.cont].loss, x[~x.cont].loss),
        "or_reversed_per_sd_loss": logit_or(x, "rev", ["loss"])["loss"],
        "or_reversed_adjusted_for_length": logit_or(x, "rev", ["loss", "log_len_ratio"]),
        "spearman_loss_vs_log_len_ratio": float(spearmanr(x.loss, x.log_len_ratio).statistic),
        # added after review
        "auroc_contested_vs_confirmed": auroc(x[x.cont].loss, x[x.conf].loss),
        "auroc_contested_vs_reversed": auroc(x[x.cont].loss, x[x.rev].loss),
        "chi2_contested_by_tertile_p": float(
            chi2_contingency([[a, b - a] for a, b in zip(k("cont"), n, strict=True)])[1]
        ),
        "or_reversed_adjusted_for_gap": logit_or(x, "rev", ["loss", "uf_gap"]),
        "or_reversed_adjusted_for_gap_and_length": logit_or(x, "rev", ["loss", "uf_gap", "log_len_ratio"]),
    }


def sample_table(strata: dict[str, str], items: dict[str, dict], sels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    h = pd.DataFrame(
        [
            {
                "prompt_id": k.split(":", 1)[1],
                "panel": s,
                "log_len_ratio": math.log(items[k]["len_other"] / items[k]["len_ref"]),
                "uf_gap": items[k]["score_chosen"] - items[k]["score_rejected"],
            }
            for k, s in strata.items()
            if items[k]["stratum"] == "H20_nontie" and s != "Missing"
        ]
    )
    for name, sel in sels.items():
        h[name] = sel.learning_order.reindex(h.prompt_id).to_numpy()
    assert h[list(SELECTORS)].notna().all().all(), "a sampled pair is missing from a selector file"
    h["rev"], h["conf"], h["cont"] = h.panel == "Reversed", h.panel == "Confirmed", h.panel == "Contested"
    return h


def compute() -> dict:
    items_list, _ = runner.build_items()
    items = {it["item_key"]: it for it in items_list}
    strata = panel_strata()
    check_strata(strata, items)
    sels = selector_files()
    h = sample_table(strata, items, sels)
    bs = {name: per_selector(h, name) for name in SELECTORS}
    q = bs["Qwen2.5-7B"]
    rev_p = [r["reversed"]["p"] for r in q["tertiles"]]
    res = {"n_H20_nontie_nonmissing": len(h), "full_frame": full_frame(sels), "by_selector": bs}
    res["verdicts"] = {
        "T1_gradient": bool(q["trend_reversed"]["z"] > 0 and q["trend_reversed"]["p"] < 0.05 and rev_p[0] < rev_p[2]),
        "T1_monotone": bool(rev_p[0] < rev_p[1] < rev_p[2]),
        "T2_survives_length": bool(q["or_reversed_adjusted_for_length"]["loss"]["lo"] > 1),
        "T3_all_selectors_or_above_1": bool(all(b["or_reversed_per_sd_loss"]["or"] > 1 for b in bs.values())),
        "T4_contested_share_flat": bool(
            all(
                0.40 <= b["auroc_contested_vs_not"]["auroc"] <= 0.60 and b["trend_contested"]["p"] > 0.05
                for b in bs.values()
            )
        ),
    }
    # added after review
    raw_p = {}
    for name, b in bs.items():
        raw_p[f"{name}: trend reversed"] = b["trend_reversed"]["p"]
        raw_p[f"{name}: trend confirmed"] = b["trend_confirmed"]["p"]
        raw_p[f"{name}: OR per SD loss"] = b["or_reversed_per_sd_loss"]["p"]
        raw_p[f"{name}: OR adjusted for length"] = b["or_reversed_adjusted_for_length"]["loss"]["p"]
        raw_p[f"{name}: AUROC reversed vs confirmed"] = b["auroc_reversed_vs_confirmed"]["p"]
    res["holm_adjusted_p"] = holm(raw_p)
    rc = h[h.rev | h.conf]
    res["uf_gap_median"] = {
        "reversed": float(rc[rc.rev].uf_gap.median()),
        "confirmed": float(rc[rc.conf].uf_gap.median()),
    }
    res["without_same_family_judge"] = {}
    for name, drop in SAME_FAMILY_JUDGE.items():
        s2 = panel_strata(tuple(j for j in JUDGES if j != drop))
        h2 = sample_table(s2, items, sels)
        b2 = per_selector(h2, name)
        res["without_same_family_judge"][name] = {
            "judge_dropped": drop,
            "n": len(h2),
            "reversed": int(h2.rev.sum()),
            "confirmed": int(h2.conf.sum()),
            "or_reversed_per_sd_loss": b2["or_reversed_per_sd_loss"],
            "trend_reversed": b2["trend_reversed"],
        }
    return res


def pct(w: dict) -> str:
    return f"{w['k']}/{w['n']} = {100 * w['p']:.0f}% [{100 * w['lo']:.0f}, {100 * w['hi']:.0f}]"


def orci(o: dict) -> str:
    return f"{o['or']:.2f} [{o['lo']:.2f}, {o['hi']:.2f}]"


def auci(a: dict) -> str:
    return f"{a['auroc']:.2f} [{a['lo']:.2f}, {a['hi']:.2f}]"


def summary(r: dict) -> str:
    f, v, bs = r["full_frame"], r["verdicts"], r["by_selector"]

    def yes(b: bool) -> str:
        return "**yes**" if b else "**no**"

    n = r["n_H20_nontie_nonmissing"]
    L = [
        "# Experiment 1 follow-up: Selective DPO's loss vs the panel's verdicts",
        "",
        "Exploratory, $0, no API calls; output of `experiment_01_judge_panel/analyze_loss.py`. The tests and readout rules were fixed before",
        "the results were seen and then checked by an independent review (see the script header). A mean validation",
        "loss above ln 2 ≈ 0.693 means the mean held-out implicit-reward margin of the reference models is negative,",
        "i.e. tilted toward the UF-rejected response; the tilt is small. Caveats: H20 non-tie pairs only, n = 195; the",
        "Experiment 1 items overlap the calibration sample; a panel reversal is not yet a verified label error (82% of",
        "reversals favour the longer response); reference models, judges and the UF labeller are all LLMs.",
        "",
        "## Pre-specified tests",
        "",
        "| Test | Rule | Result |",
        "|---|---|---|",
        f"| T1 loss gradient (Qwen2.5-7B) | reversal trend z > 0 and p < 0.05; top tertile above bottom | {yes(v['T1_gradient'])} (monotone: {yes(v['T1_monotone'])}) |",
        f"| T2 survives length | length-adjusted loss OR, CI above 1 | {yes(v['T2_survives_length'])} |",
        f"| T3 other selectors | unadjusted loss OR > 1 for all four orderings | {yes(v['T3_all_selectors_or_above_1'])} |",
        f"| T4 contested share flat (pre-registered as 'blind to ambiguity'; see below) | contested AUROC in [0.40, 0.60] and trend p > 0.05, all four | {yes(v['T4_contested_share_flat'])} |",
        "",
        "## Added after review (not pre-specified)",
        "",
        "- **Multiple testing.** Holm-adjusted p over the 20 directional tests (5 per ordering): "
        + "; ".join(
            f"{s} max {max(p for k2, p in r['holm_adjusted_p'].items() if k2.startswith(s + ':')):.3f}" for s in bs
        ),
        f"- **The labeller's own score gap.** Median UF score gap (chosen minus rejected) is {r['uf_gap_median']['reversed']:.1f} for "
        f"panel-reversed pairs and {r['uf_gap_median']['confirmed']:.1f} for confirmed ones, so reversals concentrate where GPT-4 scored "
        f"the two responses as close. Qwen loss OR adjusted for the gap: {orci(bs['Qwen2.5-7B']['or_reversed_adjusted_for_gap']['loss'])}; "
        f"for gap and length: {orci(bs['Qwen2.5-7B']['or_reversed_adjusted_for_gap_and_length']['loss'])}.",
        "- **Score ties across the full frame** (not judged by the panel): the share of UF score ties by Qwen loss decile is "
        + ", ".join(f"{100 * w['p']:.0f}%" for w in f["tie_share_by_qwen_loss_decile"])
        + " (decile 1 to 10). AUROC of loss for tie vs "
        "non-tie: " + "; ".join(f"{s} {auci(a)}" for s, a in f["auroc_loss_for_tie"].items()) + ".",
        "- **Same-family judges.** "
        + "; ".join(
            f"{s} ordering without {w['judge_dropped']} (n = {w['n']}, {w['reversed']} reversed): OR {orci(w['or_reversed_per_sd_loss'])}, "
            f"trend p = {w['trend_reversed']['p']:.4f}"
            for s, w in r["without_same_family_judge"].items()
        )
        + ".",
        "- **The contested proxy.** It is mostly a judge's two orders disagreeing (93 of 100 contested pairs), so it measures judge "
        "uncertainty, not ambiguity in general. Its AUROC CI and the split by panel class, per ordering: "
        + "; ".join(
            f"{s} vs not {auci(b['auroc_contested_vs_not'])}, vs confirmed {b['auroc_contested_vs_confirmed']['auroc']:.2f}, "
            f"vs reversed {b['auroc_contested_vs_reversed']['auroc']:.2f}, chi-square by tertile p = {b['chi2_contested_by_tertile_p']:.2f}"
            for s, b in bs.items()
        )
        + ". Contested pairs sit between confirmed and reversed pairs on loss.",
        f"- **Size of the tilt.** Median implied probability of the UF-chosen response, exp(-mean loss): H20 "
        f"{f['median_implied_p_chosen']['H20']:.3f}, H50 {f['median_implied_p_chosen']['H50']:.3f}, E20 {f['median_implied_p_chosen']['E20']:.3f}. "
        f"Pairs with every checkpoint's loss above ln 2: all {pct(f['all_checkpoints_above_ln2']['all'])}, H50 "
        f"{pct(f['all_checkpoints_above_ln2']['H50'])}, H20 {pct(f['all_checkpoints_above_ln2']['H20'])}.",
        "",
        "## Full frame (Qwen2.5-7B ordering): pairs with a negative mean margin (mean loss > ln 2)",
        "",
        "H20 is the top 20% by this loss, so its 100% follows from 31% of all pairs lying above ln 2.",
        "",
        "| Slice | Share |",
        "|---|---|",
        f"| All (N = {f['N']:,}) | {pct(f['mean_loss_above_ln2']['all'])} |",
        f"| E20 | {pct(f['mean_loss_above_ln2']['E20'])} |",
        f"| H50 (discarded half) | {pct(f['mean_loss_above_ln2']['H50'])} |",
        f"| H20 | {pct(f['mean_loss_above_ln2']['H20'])} |",
        "",
    ]
    for name, b in bs.items():
        L += [
            f"## {name} ordering (H20 non-tie sample, n = {n})",
            "",
            "| Loss tertile | Loss range | Reversed | Confirmed | Contested |",
            "|---|---|---|---|---|",
        ]
        for t in b["tertiles"]:
            L.append(
                f"| {t['tertile']} | {t['loss_min']:.3f}–{t['loss_max']:.3f} | {pct(t['reversed'])} | {pct(t['confirmed'])} | {pct(t['contested'])} |"
            )
        ad = b["or_reversed_adjusted_for_length"]
        L += [
            "",
            f"- Trend (Cochran–Armitage): reversed z = {b['trend_reversed']['z']:.2f}, p = {b['trend_reversed']['p']:.4f}; "
            f"confirmed z = {b['trend_confirmed']['z']:.2f}, p = {b['trend_confirmed']['p']:.4f}; "
            f"contested z = {b['trend_contested']['z']:.2f}, p = {b['trend_contested']['p']:.4f}",
            f"- AUROC of loss: reversed vs confirmed {auci(b['auroc_reversed_vs_confirmed'])}; contested vs not {auci(b['auroc_contested_vs_not'])}",
            f"- Odds ratio of reversal per SD of loss: {orci(b['or_reversed_per_sd_loss'])}; adjusted for log length ratio: "
            f"{orci(ad['loss'])} (length OR {orci(ad['log_len_ratio'])}); adjusted for the UF score gap: "
            f"{orci(b['or_reversed_adjusted_for_gap']['loss'])}; for gap and length: {orci(b['or_reversed_adjusted_for_gap_and_length']['loss'])}",
            f"- Spearman(loss, log length ratio) = {b['spearman_loss_vs_log_len_ratio']:.2f}; "
            f"sample pairs with mean loss > ln 2: {pct(b['share_loss_above_ln2'])}",
            "",
        ]
    return "\n".join(L)


def rounded(o):
    if isinstance(o, float):
        return round(o, 6) + 0.0  # + 0.0 turns -0.0 into 0.0
    if isinstance(o, dict):
        return {k: rounded(v) for k, v in o.items()}
    if isinstance(o, list):
        return [rounded(v) for v in o]
    return o


def main() -> None:
    ap = argparse.ArgumentParser(description="Selective DPO's loss vs the Experiment 1 panel verdicts; no API calls.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true", help="write results/loss_vs_panel.json and .md")
    g.add_argument("--check", action="store_true", help="compare with results/ and exit 1 on any difference")
    args = ap.parse_args()
    r = rounded(compute())
    js, md = json.dumps(r, indent=1) + "\n", summary(r)
    if args.check:
        same = OUT_JSON.exists() and OUT_JSON.read_text() == js and OUT_MD.exists() and OUT_MD.read_text() == md
        print(f"[{'same' if same else 'DIFF'}] loss_vs_panel.json and loss_vs_panel.md vs results/")
        sys.exit(0 if same else 1)
    if args.write:
        OUT_JSON.write_text(js)
        OUT_MD.write_text(md)
        print(f"wrote {OUT_JSON.relative_to(ROOT)} and {OUT_MD.relative_to(ROOT)}")
    print(md, end="")


if __name__ == "__main__":
    main()
