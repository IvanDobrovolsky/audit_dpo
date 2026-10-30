"""Experiment 1 (judge panel): protocol metrics recomputed from the archived raw log. No API calls.

Inputs: ``raw/panel_raw.jsonl.gz`` (latest record per request_key), ``raw/panel_ledger.jsonl.gz`` (spend),
and the pinned data in ``data/`` (to rebuild the sample, response lengths and request keys).

Metrics (protocol sections 1 and 6):
- validity per judge, with API errors kept separate from INVALID outputs (A1);
- CC_j on RewardBench-2: an item counts as correct only if BOTH orders pick the reference (B1);
- position-following rate PF_j separately on RB2 and on E20 non-tie, plus its A-vs-B direction (A2);
- panel strata on UF (Reversed / Confirmed / judge-disagree / order-inconsistent / missing);
- D = R_H20 - R_E20 with a Newcombe hybrid-Wilson interval;
- length diagnostics: share of reversals where the UF-rejected response is longer vs the base rate,
  and each judge's rate of choosing the longer response.

Provenance checks (always run, printed first): the as-run script, sample, template and data hashes match
``results/freeze_record.json``, and every logged request_key/payload hash is reproduced by re-rendering
the requests from the pinned data.

Usage (from the repo root):
    nice .venv/bin/python experiment_01_judge_panel/analyze_panel.py            # print
    nice .venv/bin/python experiment_01_judge_panel/analyze_panel.py --check    # compare with results/
    nice .venv/bin/python experiment_01_judge_panel/analyze_panel.py --write    # overwrite results/
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent  # experiment_01_judge_panel/
ROOT = HERE  # raw/ and results/ live here
REPO_ROOT = HERE.parent  # data/ and runs/ live at the repo root
_spec = importlib.util.spec_from_file_location("run_panel", HERE / "run_panel.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

RAW = ROOT / "raw" / "panel_raw.jsonl.gz"
LEDGER = ROOT / "raw" / "panel_ledger.jsonl.gz"
# The runner byte-identical to the freeze record's script_sha256. Kept outside git (it reads the old local layout);
# the check is skipped when the file is absent.
AS_RUN_SCRIPT = REPO_ROOT / "data" / "as-run" / "run_panel_as_run.py.gz"
SAMPLE_MANIFEST = ROOT / "raw" / "panel_sample_manifest.json.gz"
RESULTS = ROOT / "results"
FREEZE = RESULTS / "freeze_record.json"
METRICS_JSON = RESULTS / "panel_metrics.json"
SUMMARY_MD = RESULTS / "panel_summary.md"
Z = 1.959963984540054
JUDGES = ["J1", "J2", "J3"]
ORDERS = ["o1", "o2"]


def wilson(k, n):
    if n == 0:
        return {"k": k, "n": n, "p": None, "lo": None, "hi": None}
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return {"k": k, "n": n, "p": p, "lo": max(0.0, c - h), "hi": min(1.0, c + h)}


def newcombe(a, b):
    """Difference of two proportions a-b with the Newcombe hybrid score interval."""
    if a["n"] == 0 or b["n"] == 0:
        return None
    d = a["p"] - b["p"]
    lo = d - math.sqrt((a["p"] - a["lo"]) ** 2 + (b["hi"] - b["p"]) ** 2)
    hi = d + math.sqrt((a["hi"] - a["p"]) ** 2 + (b["p"] - b["lo"]) ** 2)
    return {"diff": d, "lo": lo, "hi": hi}


def provenance(items: list[dict], raw_rows: list[dict]) -> list[tuple[str, bool, str]]:
    """Check the links between the archive, the code and the pinned data.

    Returns (check, passed, detail) tuples; passed is None for a skipped check.
    """
    fz = json.loads(FREEZE.read_text())
    checks = []
    if AS_RUN_SCRIPT.exists():
        as_run = hashlib.sha256(gzip.decompress(AS_RUN_SCRIPT.read_bytes())).hexdigest()
        checks.append(("as-run script sha256 = freeze script_sha256", as_run == fz["script_sha256"], as_run[:12]))
    else:
        checks.append(("as-run script sha256 = freeze script_sha256", None, "data/as-run/ absent"))
    manifest = [{k: it[k] for k in ("item_key", "set", "stratum", "reserve", "collision")} for it in items]
    m_sha = runner.sha256_bytes(runner.canon(manifest))
    checks.append(
        ("rebuilt sample sha256 = freeze sample_manifest_sha256", m_sha == fz["sample_manifest_sha256"], m_sha[:12])
    )
    archived = json.loads(gzip.decompress(SAMPLE_MANIFEST.read_bytes()))
    checks.append(
        ("rebuilt sample = raw/panel_sample_manifest.json.gz", archived == manifest, f"{len(manifest)} items")
    )
    t_sha = runner.sha256_bytes(runner.TEMPLATE.encode("utf-8"))
    s_sha = runner.sha256_bytes(runner.SYSTEM_PROMPT.encode("utf-8"))
    checks.append(
        (
            "template and system prompt sha256 = freeze",
            (t_sha, s_sha) == (fz["template_sha256"], fz["system_prompt_sha256"]),
            t_sha[:12],
        )
    )
    data_ok = (runner.sha256_file(runner.UF_PARQUET), runner.sha256_file(runner.RB2_PARQUET)) == (
        fz["uf_parquet_sha256"],
        fz["rb2_parquet_sha256"],
    )
    checks.append(("UF and RB2 parquet sha256 = freeze", data_ok, "data/hf/..."))
    expected = {r["request_key"]: r["payload_sha256"] for r in runner.requests_for(items)}
    hit = sum(1 for r in raw_rows if expected.get(r["request_key"]) == r["payload_sha256"])
    checks.append(
        (
            "logged request_key + payload_sha256 reproduced from pinned data",
            hit == len(raw_rows),
            f"{hit}/{len(raw_rows)} log lines",
        )
    )
    return checks


def compute(items: list[dict], raw_rows: list[dict]) -> dict:
    item = {it["item_key"]: it for it in items}
    latest = {}
    for r in raw_rows:
        latest[r["request_key"]] = r
    recs = list(latest.values())

    # verdict codes relative to the reference: C picked reference, R picked other, X invalid, E API error
    code = {}
    letter = {}
    for r in recs:
        key = (r["item_key"], r["judge"], r["order"])
        if r["status"] != 200:
            code[key] = "E"
        elif r["letter"] is None:
            code[key] = "X"
        else:
            ref_slot = "A" if r["order"] == "o1" else "B"
            code[key] = "C" if r["letter"] == ref_slot else "R"
            letter[key] = r["letter"]

    out = {"n_records": len(recs)}
    # A1 validity
    for j in JUDGES:
        jr = [r for r in recs if r["judge"] == j]
        api_err = sum(1 for r in jr if r["status"] != 200)
        ok = [r for r in jr if r["status"] == 200]
        valid = sum(1 for r in ok if r["letter"] is not None)
        first = sum(1 for r in ok if r["letter"] is not None and r["attempts"] == 1)
        bad_texts = Counter(r["text"] for r in ok if r["letter"] is None).most_common(5)
        out[f"A1_{j}"] = {
            "valid_of_ok": wilson(valid, len(ok)),
            "first_attempt_valid": wilson(first, len(ok)),
            "api_errors_final": api_err,
            "invalid_examples": bad_texts,
        }

    def both(k, j):
        return code.get((k, j, "o1")), code.get((k, j, "o2"))

    rb_keys = [it["item_key"] for it in items if it["set"] == "RB2" and not it["collision"]]
    e20_keys = [
        it["item_key"] for it in items if it["stratum"] == "E20_nontie" and not it["reserve"] and not it["collision"]
    ]
    h20_keys = [
        it["item_key"] for it in items if it["stratum"] == "H20_nontie" and not it["reserve"] and not it["collision"]
    ]

    for j in JUDGES:
        # B1: CC_j = both orders correct; per subset too
        for name, keys in (
            ("all", rb_keys),
            ("Focus", [k for k in rb_keys if ":Focus:" in k]),
            ("Math", [k for k in rb_keys if ":Math:" in k]),
        ):
            dec = [k for k in keys if all(c in ("C", "R") for c in both(k, j))]
            cc = sum(1 for k in dec if both(k, j) == ("C", "C"))
            out[f"B1_CC_{j}_{name}"] = {**wilson(cc, len(dec)), "excluded_missing": len(keys) - len(dec)}
        # A2: position-following separately on RB2 and E20 non-tie, with direction
        for name, keys in (("RB2", rb_keys), ("E20", e20_keys)):
            n_aa = n_bb = dec = 0
            for k in keys:
                a, b = letter.get((k, j, "o1")), letter.get((k, j, "o2"))
                if a is None or b is None:
                    continue
                dec += 1
                if a == b == "A":
                    n_aa += 1
                elif a == b == "B":
                    n_bb += 1
            pf = wilson(n_aa + n_bb, dec)
            pf["direction_A_minus_B"] = (n_aa - n_bb) / (n_aa + n_bb) if (n_aa + n_bb) else None
            out[f"A2_PF_{j}_{name}"] = pf
        # length preference: share of decisive verdicts choosing the longer response (lengths differ)
        for name, keys in (("RB2", rb_keys), ("UF_H20", h20_keys), ("UF_E20", e20_keys)):
            longer = tot = 0
            for k in keys:
                it = item[k]
                if it["len_ref"] == it["len_other"]:
                    continue
                ref_longer = it["len_ref"] > it["len_other"]
                for o in ORDERS:
                    c = code.get((k, j, o))
                    if c in ("C", "R"):
                        tot += 1
                        chose_ref = c == "C"
                        longer += int(chose_ref == ref_longer)
            out[f"LEN_{j}_{name}_chooses_longer"] = wilson(longer, tot)

    # panel strata on UF
    for name, keys in (("H20_nontie", h20_keys), ("E20_nontie", e20_keys)):
        cats = Counter()
        rev_keys = []
        for k in keys:
            vs = [code.get((k, j, o)) for j in JUDGES for o in ORDERS]
            if any(v is None for v in vs):
                cats["not_sent"] += 1
                continue
            if any(v in ("X", "E") for v in vs):
                cats["AM_missing"] += 1
                continue
            per_judge = []
            for j in JUDGES:
                a, b = code[(k, j, "o1")], code[(k, j, "o2")]
                per_judge.append(a if a == b else "S")
            if all(v == "R" for v in vs):
                cats["Reversed"] += 1
                rev_keys.append(k)
            elif all(v == "C" for v in vs):
                cats["Confirmed"] += 1
            elif "S" not in per_judge:
                cats["AJ_judges_disagree"] += 1
            else:
                cats["AO_order_inconsistent"] += 1
        n_all = sum(
            cats[c] for c in ("Reversed", "Confirmed", "AJ_judges_disagree", "AO_order_inconsistent", "AM_missing")
        )
        n_ok = n_all - cats["AM_missing"]
        base_rej_longer = sum(1 for k in keys if item[k]["len_other"] > item[k]["len_ref"]) / len(keys)
        out[f"UF_{name}"] = {
            "counts": dict(cats),
            "n_all": n_all,
            "n_without_missing": n_ok,
            "Reversed_of_all": wilson(cats["Reversed"], n_all),
            "Reversed_of_nonmissing": wilson(cats["Reversed"], n_ok),
            "Confirmed_of_all": wilson(cats["Confirmed"], n_all),
            "reversed_with_UF_rejected_longer": wilson(
                sum(1 for k in rev_keys if item[k]["len_other"] > item[k]["len_ref"]), len(rev_keys)
            ),
            "base_rate_UF_rejected_longer_in_stratum": base_rej_longer,
            "reversed_keys": rev_keys,
        }
    out["D_reversed_H20_minus_E20_of_all"] = newcombe(
        out["UF_H20_nontie"]["Reversed_of_all"], out["UF_E20_nontie"]["Reversed_of_all"]
    )
    out["K3_forecast"] = {"rule": "R_nt >= 0.1028 at H20 (protocol 6)", "R_nt": out["UF_H20_nontie"]["Reversed_of_all"]}
    out["spend_usd"] = runner.Ledger(LEDGER).summary()
    return out


def fmt(w):
    if not w or w.get("p") is None:
        return "n/a"
    return f"{100 * w['p']:.1f}% [{100 * w['lo']:.1f}, {100 * w['hi']:.1f}] ({w['k']}/{w['n']})"


def summary(m: dict) -> str:
    lines = [
        "# Experiment 1 (judge panel): protocol metrics",
        "",
        f"Spend: ${m['spend_usd']['total_spent']:.2f} (cap $6.00)",
        "",
    ]
    lines.append(
        "| Judge | Valid (of OK calls) | API errors | B1 CC both orders correct (RB2) | PF position-following RB2 | PF E20 | Chooses longer (UF H20) |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for j in JUDGES:
        lines.append(
            f"| {j} | {fmt(m[f'A1_{j}']['valid_of_ok'])} | {m[f'A1_{j}']['api_errors_final']} | {fmt(m[f'B1_CC_{j}_all'])} | {fmt(m[f'A2_PF_{j}_RB2'])} | {fmt(m[f'A2_PF_{j}_E20'])} | {fmt(m[f'LEN_{j}_UF_H20_chooses_longer'])} |"
        )
    lines.append("")
    for name in ("H20_nontie", "E20_nontie"):
        u = m[f"UF_{name}"]
        lines.append(
            f"**{name}**: counts {u['counts']}; Reversed {fmt(u['Reversed_of_all'])}; Confirmed {fmt(u['Confirmed_of_all'])}; "
            f"reversals with UF-rejected longer {fmt(u['reversed_with_UF_rejected_longer'])} vs base rate {100 * u['base_rate_UF_rejected_longer_in_stratum']:.1f}%"
        )
    d = m["D_reversed_H20_minus_E20_of_all"]
    if d:
        lines.append(f"\nD (Reversed H20 - E20): {100 * d['diff']:.1f} pp [{100 * d['lo']:.1f}, {100 * d['hi']:.1f}]")
    return "\n".join(lines) + "\n"


def compare_text(name: str, new: str, path: Path) -> bool:
    """Byte comparison with the archived file."""
    old = path.read_text(encoding="utf-8")
    if new == old:
        print(f"[same] {name}: byte-identical to {path.relative_to(ROOT)}")
        return True
    a, b = old.splitlines(), new.splitlines()
    diff = [
        i + 1 for i in range(max(len(a), len(b))) if (a[i] if i < len(a) else None) != (b[i] if i < len(b) else None)
    ]
    print(f"[DIFF] {name}: {len(diff)} line(s) differ from {path.relative_to(ROOT)}: lines {diff[:20]}")
    for i in diff[:5]:
        print(f"  archived line {i}: {a[i - 1] if i <= len(a) else None!r}")
        print(f"  computed line {i}: {b[i - 1] if i <= len(b) else None!r}")
    return False


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Experiment 1 (judge panel) metrics from the archived raw log; no API calls."
    )
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true", help="write results/panel_metrics.json and results/panel_summary.md")
    g.add_argument("--check", action="store_true", help="compare with results/ and exit 1 on any difference")
    args = ap.parse_args()

    items, _ = runner.build_items()
    raw_rows = runner.read_jsonl(RAW)
    prov = provenance(items, raw_rows)
    for name, ok, detail in prov:
        print(f"[{'skip' if ok is None else 'ok' if ok else 'FAIL'}] {name} ({detail})")
    m = compute(items, raw_rows)
    metrics_text = json.dumps(m, indent=1, default=str)
    md = summary(m)

    if args.check:
        same_json = compare_text("metrics JSON", metrics_text, METRICS_JSON)
        same_md = compare_text("summary", md, SUMMARY_MD)
        sys.exit(0 if (same_json and same_md and all(ok is not False for _, ok, _ in prov)) else 1)
    if args.write:
        METRICS_JSON.write_text(metrics_text)
        SUMMARY_MD.write_text(md)
        print(f"wrote {METRICS_JSON.relative_to(ROOT)} and {SUMMARY_MD.relative_to(ROOT)}")
    print()
    print(md, end="")


if __name__ == "__main__":
    main()
