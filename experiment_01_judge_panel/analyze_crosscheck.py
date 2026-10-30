"""Experiment 1 (judge panel) cross-check: retest reproducibility and cross-model confirmation of panel reversals.

Inputs: ``raw/crosscheck_raw.jsonl.gz`` (cross-check log), ``raw/panel_raw.jsonl.gz`` (panel verdicts),
``results/crosscheck_plan.json`` (item plan) and the pinned data in ``data/`` (response lengths). No API calls.
The plan is also recomputed from the panel log and must equal ``results/crosscheck_plan.json``.

Usage (from the repo root):
    nice .venv/bin/python experiment_01_judge_panel/analyze_crosscheck.py            # print
    nice .venv/bin/python experiment_01_judge_panel/analyze_crosscheck.py --check    # compare with results/
    nice .venv/bin/python experiment_01_judge_panel/analyze_crosscheck.py --write    # overwrite results/
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent  # experiment_01_judge_panel/
ROOT = HERE  # raw/ and results/ live here


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load("run_panel")
CC = _load("run_crosscheck")

PANEL_RAW = ROOT / "raw" / "panel_raw.jsonl.gz"
CROSS_RAW = ROOT / "raw" / "crosscheck_raw.jsonl.gz"
PLAN = ROOT / "results" / "crosscheck_plan.json"
SUMMARY_MD = ROOT / "results" / "crosscheck_summary.md"
Z = 1.959963984540054


def wilson(k, n):
    if n == 0:
        return "n/a"
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return f"{100 * p:.0f}% [{100 * max(0, c - h):.0f}-{100 * min(1, c + h):.0f}] ({k}/{n})"


def code(order, letter):
    if letter is None:
        return "X"
    return "C" if letter == ("A" if order == "o1" else "B") else "R"


def summarize(items: list[dict], plan: dict) -> str:
    item = {i["item_key"]: i for i in items}
    first = {}
    for r in R.read_jsonl(PANEL_RAW):
        first[r["request_key"]] = r
    first_letter = {(r["item_key"], r["judge"], r["order"]): r.get("letter") for r in first.values()}
    diag = {}
    for r in R.read_jsonl(CROSS_RAW):
        diag[(r["part"], r["model"], r["item_key"], r["order"])] = r
    lines = ["# Diagnostic: reproducibility and cross-model check", ""]
    spent = sum((r.get("cost_usd") or 0) for r in diag.values())
    lines.append(
        f"Diagnostic spend ${spent:.2f}. Records {len(diag)}; non-200: {Counter(r['status'] for r in diag.values() if r['status'] != 200)}"
    )
    lines.append("")
    # Retest
    lines.append("## 1. Re-run of the original judges (same prompts, temperature 0)")
    for j in ("J1", "J2", "J3"):
        same = tot = 0
        for k in plan["retest_keys"]:
            for o in ("o1", "o2"):
                r = diag.get(("R", j, k, o))
                a = first_letter.get((k, j, o))
                if r and r["letter"] and a:
                    tot += 1
                    same += int(r["letter"] == a)
        lines.append(f"- {j}: same answer as the first run {wilson(same, tot)}")
    lines.append("")
    # Per model behaviour
    cat = {}
    for k in plan["model_keys"]:
        r = next((diag[x] for x in diag if x[0] == "M" and x[2] == k), None)
        cat[k] = r["panel_category"] if r else None
    groups = defaultdict(list)
    for k in plan["model_keys"]:
        groups[(item[k]["stratum"], cat[k])].append(k)
    lines.append("## 2. Other models on the same pairs (both orders)")
    lines.append(
        "| Model | H20 order-consistent | On the 49 panel-Reversed pairs: also reverses (both orders) | keeps GPT-4 label (both orders) | On panel-Confirmed pairs: agrees (both orders) |"
    )
    lines.append("|---|---|---|---|---|")
    models = ("SONNET5", "GPT41", "GEMFL", "GLMAIR")
    per_model_rev = {}
    for m in models:
        cons = n_h = 0
        rr = cc = n_rev = 0
        agree = n_conf = 0
        for k in plan["model_keys"]:
            a, b = diag.get(("M", m, k, "o1")), diag.get(("M", m, k, "o2"))
            if not a or not b or not a["letter"] or not b["letter"]:
                continue
            ca, cb = code("o1", a["letter"]), code("o2", b["letter"])
            if item[k]["stratum"] == "H20_nontie":
                n_h += 1
                cons += int(ca == cb)
            if cat[k] == "Reversed":
                n_rev += 1
                rr += int(ca == cb == "R")
                cc += int(ca == cb == "C")
                per_model_rev.setdefault(m, {})[k] = (ca, cb)
            if cat[k] == "Confirmed":
                n_conf += 1
                agree += int(ca == cb == "C")
        lines.append(
            f"| {m} | {wilson(cons, n_h)} | {wilson(rr, n_rev)} | {wilson(cc, n_rev)} | {wilson(agree, n_conf)} |"
        )
    # how many of the panel reversals are confirmed by >= 3 of 4 other models
    rev_keys = [k for k in plan["model_keys"] if cat[k] == "Reversed"]
    votes = Counter()
    for k in rev_keys:
        votes[sum(1 for m in models if per_model_rev.get(m, {}).get(k) == ("R", "R"))] += 1
    lines.append("")
    lines.append(
        f"Panel-Reversed pairs by number of the 4 other models that also reverse them in both orders: {dict(sorted(votes.items()))} (of {len(rev_keys)})"
    )
    strong = sum(n for v, n in votes.items() if v >= 3)
    lines.append(f"Reversed by >= 3 of 4 other models: {wilson(strong, len(rev_keys))}")
    # length: among pairs where >=3 others also reverse, share with UF-rejected longer
    sk = [k for k in rev_keys if sum(1 for m in models if per_model_rev.get(m, {}).get(k) == ("R", "R")) >= 3]
    if sk:
        lines.append(
            f"Of those, UF-rejected (now preferred) response is longer: {wilson(sum(1 for k in sk if item[k]['len_other'] > item[k]['len_ref']), len(sk))}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment 1 cross-check summary from the archived logs; no API calls.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true", help="write results/crosscheck_summary.md")
    g.add_argument("--check", action="store_true", help="compare with results/ and exit 1 on any difference")
    args = ap.parse_args()

    items, _ = R.build_items()
    plan = json.loads(PLAN.read_text())
    recomputed, _, _ = CC.build_plan(items, PANEL_RAW)
    plan_ok = recomputed == plan
    print(
        f"[{'ok' if plan_ok else 'FAIL'}] item plan recomputed from raw/panel_raw.jsonl.gz = results/crosscheck_plan.json "
        f"({len(plan['retest_keys'])} retest items, {len(plan['model_keys'])} model items)"
    )
    md = summarize(items, plan)

    if args.check:
        same = md == SUMMARY_MD.read_text(encoding="utf-8")
        if same:
            print(f"[same] summary: byte-identical to {SUMMARY_MD.relative_to(ROOT)}")
        else:
            a, b = SUMMARY_MD.read_text(encoding="utf-8").splitlines(), md.splitlines()
            diff = [
                i + 1
                for i in range(max(len(a), len(b)))
                if (a[i] if i < len(a) else None) != (b[i] if i < len(b) else None)
            ]
            print(f"[DIFF] summary: lines {diff[:20]} differ from {SUMMARY_MD.relative_to(ROOT)}")
        sys.exit(0 if (same and plan_ok) else 1)
    if args.write:
        SUMMARY_MD.write_text(md)
        print(f"wrote {SUMMARY_MD.relative_to(ROOT)}")
    print()
    print(md, end="")


if __name__ == "__main__":
    main()
