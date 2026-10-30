"""Experiment 1 (judge panel), follow-up cross-check run on 2026-10-04: reproducibility and other models.

DO NOT RE-RUN. The log is archived as ``raw/crosscheck_raw.jsonl.gz`` (smoke test:
``raw/crosscheck_raw_smoke.jsonl.gz``), the item plan as ``results/crosscheck_plan.json`` and the summary
as ``results/crosscheck_summary.md``; recompute it with ``analyze_crosscheck.py`` (no API calls).
The paid stages refuse to start unless ``--i-understand-this-spends-money`` is passed. The free stage
``plan`` recomputes the item plan from the panel log and compares it with ``results/crosscheck_plan.json``.

Part R (retest): re-send the original three judges on 50 H20 items (25 panel-Reversed, 25 order-inconsistent)
in both orders, and compare with the panel run (temperature 0 reproducibility).
Part M (other models): four additional models judge 150 items in both orders: all panel-Reversed H20 items,
up to 50 order-inconsistent H20 items, 25 Confirmed H20 items and 26 Confirmed E20 items (hash-chosen).
Models: Claude Sonnet 5 (reasoning off; ignores temperature), GPT-4.1 (labeller family, diagnostic only),
Gemini 3.1 Flash-Lite (minimal reasoning), GLM-4.5-Air (reasoning off, Novita BF16).

Same frozen template and system prompt as the panel run (imported from ``run_panel.py``). Hard cap $2.00
(own ledger). Full responses are logged. The OpenRouter key is read from OPENROUTER_API_KEY inside this
process and is never printed or saved.

Usage (from the repo root):
    nice .venv/bin/python experiment_01_judge_panel/run_crosscheck.py --stage plan   # free
    # paid (never needed again):  --stage smoke|main --i-understand-this-spends-money
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent  # experiment_01_judge_panel/
ROOT = HERE  # raw/ and results/ live here
REPO_ROOT = HERE.parent  # data/ and runs/ live at the repo root
_spec = importlib.util.spec_from_file_location("run_panel", HERE / "run_panel.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

PANEL_RAW = ROOT / "raw" / "panel_raw.jsonl.gz"
PLAN_ARCHIVED = ROOT / "results" / "crosscheck_plan.json"
OUT = REPO_ROOT / "runs" / "crosscheck"  # where a new (paid) run would write; git-ignored
CAP = 2.00
SPEND_FLAG = R.SPEND_FLAG

MODELS = {
    # original panel (retest)
    "J1": {
        "model": "mistralai/mistral-small-3.2-24b-instruct",
        "route": {"only": ["parasail"], "quantizations": ["bf16"]},
        "extra": {"temperature": 0, "seed": R.OR_SEED},
        "max_tokens": 16,
        "pin": 0.09,
        "pout": 0.30,
    },
    "J2": {
        "model": "anthropic/claude-haiku-4.5",
        "route": {"only": ["anthropic"]},
        "extra": {"temperature": 0},
        "max_tokens": 16,
        "pin": 1.00,
        "pout": 5.00,
    },
    "J3": {
        "model": "meta-llama/llama-3.3-70b-instruct",
        "route": {"only": ["novita"], "quantizations": ["bf16"]},
        "extra": {"temperature": 0, "seed": R.OR_SEED},
        "max_tokens": 16,
        "pin": 0.135,
        "pout": 0.40,
    },
    # other models (diagnostic)
    "SONNET5": {
        "model": "anthropic/claude-sonnet-5",
        "route": {"only": ["anthropic"]},
        "extra": {"reasoning": {"enabled": False}},
        "max_tokens": 16,
        "pin": 2.00,
        "pout": 10.00,
    },
    "GPT41": {
        "model": "openai/gpt-4.1",
        "route": {"only": ["openai"]},
        "extra": {"temperature": 0, "seed": R.OR_SEED},
        "max_tokens": 16,
        "pin": 2.00,
        "pout": 8.00,
    },
    "GEMFL": {
        "model": "google/gemini-3.1-flash-lite",
        "route": {"only": ["google-ai-studio"]},
        "extra": {"temperature": 0, "seed": R.OR_SEED, "reasoning": {"effort": "minimal"}},
        "max_tokens": 512,
        "pin": 0.25,
        "pout": 1.50,
    },
    "GLMAIR": {
        "model": "z-ai/glm-4.5-air",
        "route": {"only": ["novita"], "quantizations": ["bf16"]},
        "extra": {"temperature": 0, "seed": R.OR_SEED, "reasoning": {"enabled": False}},
        "max_tokens": 16,
        "pin": 0.13,
        "pout": 0.85,
    },
}


def latest_records(path: Path) -> dict:
    out = {}
    for r in R.read_jsonl(path):
        out[r["request_key"]] = r
    return out


def code_of(rec) -> str:
    if rec is None or rec.get("status") != 200 or rec.get("letter") is None:
        return "X"
    ref_slot = "A" if rec["order"] == "o1" else "B"
    return "C" if rec["letter"] == ref_slot else "R"


def build_plan(items: list[dict], panel_raw: Path = PANEL_RAW) -> tuple[dict, dict, dict]:
    """Panel category per UF item and the hash-chosen item plan. Returns (plan, cat_h20, cat_e20)."""
    first = latest_records(panel_raw)
    v = {(r["item_key"], r["judge"], r["order"]): code_of(r) for r in first.values()}

    def cats(keys):
        res = {}
        for k in keys:
            vs = [v.get((k, j, o)) for j in ("J1", "J2", "J3") for o in ("o1", "o2")]
            if None in vs or "X" in vs:
                res[k] = "missing"
            elif all(x == "R" for x in vs):
                res[k] = "Reversed"
            elif all(x == "C" for x in vs):
                res[k] = "Confirmed"
            elif all(v[(k, j, "o1")] == v[(k, j, "o2")] for j in ("J1", "J2", "J3")):
                res[k] = "JudgesDisagree"
            else:
                res[k] = "OrderInconsistent"
        return res

    h20 = [i["item_key"] for i in items if i["stratum"] == "H20_nontie" and not i["reserve"] and not i["collision"]]
    e20 = [i["item_key"] for i in items if i["stratum"] == "E20_nontie" and not i["reserve"] and not i["collision"]]
    ch, ce = cats(h20), cats(e20)

    def rank(tag: str, k: str) -> str:
        return R.hrank("diag-" + tag, k)  # recorded hash purposes; do not rename

    rev = sorted([k for k in h20 if ch[k] == "Reversed"], key=lambda k: rank("rev", k))
    ao = sorted([k for k in h20 if ch[k] == "OrderInconsistent"], key=lambda k: rank("ao", k))
    conf_h = sorted([k for k in h20 if ch[k] == "Confirmed"], key=lambda k: rank("ch", k))
    conf_e = sorted([k for k in e20 if ce[k] == "Confirmed"], key=lambda k: rank("ce", k))
    retest_keys = rev[:25] + ao[:25]
    model_keys = rev + ao[:50] + conf_h[:25] + conf_e[:26]
    plan = {
        "retest_keys": retest_keys,
        "model_keys": model_keys,
        "counts": {
            "reversed": len(rev),
            "order_inconsistent": len(ao),
            "confirmed_h20": len(conf_h),
            "confirmed_e20": len(conf_e),
        },
    }
    return plan, ch, ce


def run_paid(stage: str, items: list[dict], plan: dict, ch: dict, ce: dict) -> None:
    if not R._PAID_CALLS_ALLOWED:
        raise RuntimeError(f"paid API calls are disabled; the cross-check is archived (pass {SPEND_FLAG} to main)")
    item = {i["item_key"]: i for i in items}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plan.json").write_text(json.dumps(plan, indent=1))
    retest_keys, model_keys = plan["retest_keys"], plan["model_keys"]

    jobs = []
    for k in retest_keys:
        for j in ("J1", "J2", "J3"):
            for o in ("o1", "o2"):
                jobs.append(("R", j, k, o))
    for k in model_keys:
        for m in ("SONNET5", "GPT41", "GEMFL", "GLMAIR"):
            for o in ("o1", "o2"):
                jobs.append(("M", m, k, o))
    if stage == "smoke":
        jobs = [("M", m, model_keys[0], o) for m in ("SONNET5", "GPT41", "GEMFL", "GLMAIR") for o in ("o1", "o2")]

    key = R.read_key("OPENROUTER_API_KEY")
    http = httpx.Client(timeout=180)
    lock = threading.Lock()
    spent = {"usd": 0.0, "reserved": 0.0}
    raw = OUT / ("raw_smoke.jsonl" if stage == "smoke" else "raw.jsonl")
    done = set()
    if raw.exists():
        for r in R.read_jsonl(raw):
            if r.get("status") == 200:
                done.add((r["part"], r["model"], r["item_key"], r["order"]))
                spent["usd"] += r.get("cost_usd") or 0.0

    def one(job):
        part, m, k, o = job
        if job in done or (OUT / "KILL").exists():
            return
        it = item[k]
        a, b = (it["reference"], it["other"]) if o == "o1" else (it["other"], it["reference"])
        prompt = R.render(it["instruction"], a, b)
        cfg = MODELS[m]
        nbytes = len((R.SYSTEM_PROMPT + prompt).encode("utf-8"))
        worst = (nbytes * cfg["pin"] + cfg["max_tokens"] * cfg["pout"]) / 1e6
        with lock:
            if spent["usd"] + spent["reserved"] + worst > CAP:
                return
            spent["reserved"] += worst
        body = {
            "model": cfg["model"],
            "max_tokens": cfg["max_tokens"],
            "messages": [{"role": "system", "content": R.SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            "provider": {**cfg["route"], "allow_fallbacks": False, "data_collection": "deny"},
            "usage": {"include": True},
            **cfg["extra"],
        }
        res, attempts = None, 0
        try:
            while attempts < 6:
                attempts += 1
                try:
                    r = http.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        json=body,
                        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    )
                    res = {
                        "status": r.status_code,
                        "body": r.json() if "json" in r.headers.get("content-type", "") else {"raw": r.text[:2000]},
                    }
                except (httpx.TransportError, ValueError) as e:
                    res = {"status": -1, "body": {"error": type(e).__name__}}
                if res["status"] in (429, 500, 502, 503, -1):
                    time.sleep(5 * attempts)
                    continue
                break
        finally:
            bodyr = res["body"] if res else {}
            text = None
            cost = 0.0
            if res and res["status"] == 200 and bodyr.get("choices"):
                text = bodyr["choices"][0]["message"].get("content")
                cost = float((bodyr.get("usage") or {}).get("cost") or worst)
            with lock:
                spent["reserved"] -= worst
                spent["usd"] += cost
        code, letter = R.parse_verdict(text)
        rec = {
            "part": part,
            "model": m,
            "item_key": k,
            "order": o,
            "status": res["status"] if res else None,
            "attempts": attempts,
            "text": text,
            "parse": code,
            "letter": letter,
            "cost_usd": cost,
            "served_provider": bodyr.get("provider"),
            "served_model": bodyr.get("model"),
            "panel_category": (ch.get(k) or ce.get(k)),
            "stratum": it["stratum"],
            "response": bodyr,
        }
        with lock, open(raw, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    jobs = sorted(jobs, key=lambda j: R.hrank("diag-submit", "|".join(j)))
    with ThreadPoolExecutor(max_workers=8) as ex:
        for f in [ex.submit(one, j) for j in jobs]:
            f.result()
    print(
        json.dumps(
            {"stage": stage, "jobs": len(jobs), "spent_usd": round(spent["usd"], 4), "plan_counts": plan["counts"]}
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment 1 cross-check. Archived: do not re-run the paid stages.")
    ap.add_argument("--stage", choices=["plan", "smoke", "main"], default="plan")
    ap.add_argument(SPEND_FLAG, dest="spend_ok", action="store_true", help="required for the paid stages (smoke, main)")
    args = ap.parse_args()
    if args.stage != "plan" and not args.spend_ok:
        sys.exit(
            f"Refusing stage '{args.stage}': it makes paid API calls and the cross-check is archived "
            f"(raw/, results/). Recompute the summary with analyze_crosscheck.py. To spend money anyway, pass {SPEND_FLAG}."
        )
    items, _ = R.build_items()
    plan, ch, ce = build_plan(items)
    if args.stage == "plan":
        archived = json.loads(PLAN_ARCHIVED.read_text())
        same = plan == archived
        print(
            json.dumps(
                {
                    "plan_counts": plan["counts"],
                    "retest_items": len(plan["retest_keys"]),
                    "model_items": len(plan["model_keys"]),
                    "equals_results_crosscheck_plan_json": same,
                },
                indent=1,
            )
        )
        sys.exit(0 if same else 1)
    R._PAID_CALLS_ALLOWED = True
    run_paid(args.stage, items, plan, ch, ce)


if __name__ == "__main__":
    main()
