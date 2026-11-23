"""Preparation (S0) stage 3: token counts and the judge-panel calibration cost ledger.

Uses real per-request token counts; $0, offline, CPU only.

Recomputes the protocol's draft cost ledger (calibration run + full-panel projection) with
per-request token counts instead of 3.5 characters per token:

* J1 (Mistral tekken, chat format of ``tokcount``) and J3 (Llama-3.1 proxy for Llama-3.3): exact local
  counts from ``tokens_calibration.csv``, checked against the provider-reported ``prompt_tokens`` of
  Experiment 1 (judge panel, 2026-10-04; byte-identical payloads; joined on its payload hash).
* J2 (claude-haiku-4-5-20251001): Anthropic-billed input tokens from Experiment 1 where available;
  the other calibration payloads and the census are predicted from fits (count_tokens could not be used:
  see ``count_tokens_J2.jsonl``).
* GLM-4.5-Air (J3 alternate, battery only): pinned ``tokenizer.json``; chat string hand-rendered from the
  pinned ``chat_template.jinja`` (system, user, generation prompt, thinking off) [assumed format].
* Gemini evaluator: no local tokenizer; the J3 (Llama) count is used as a stand-in [assumed].

Outputs (run dir): ``ledger_dryrun.json``, ``tokens_J2_calibration.csv``, ``tokens_glm_battery.csv``.

Inputs: the dry-run outputs in ``runs/<run_id>/`` (``experiment_01_judge_panel/prepare_dryrun.py``) and Experiment 1's archived
log ``experiment_01_judge_panel/raw/panel_raw.jsonl.gz``.

Usage (from the repo root):  nice .venv/bin/python experiment_01_judge_panel/prepare_ledger.py --run-id dryrun-2026-10-04
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from dpoaudit import constants, formulas, hashspec

EXP01_RAW = "experiment_01_judge_panel/raw/panel_raw.jsonl.gz"  # Experiment 1 (judge panel) raw log
GLM_DIR = "data/hf/models/zai-org/GLM-4.5-Air/a24ceef6ce4f3536971efe9b778bdaa1bab18daa"
MAX_TOKENS = 16
GEMINI_MAX_OUT = 256
GEMINI_POINT_OUT = 50  # [assumed]; reproduces the $0.47 evaluator point in docs/protocol.md v1.2 §7
GEMINI_STANDIN_MARGIN = 1.25  # [assumed] Gemini tokens <= 1.25 x Llama-proxy tokens until the smoke test counts them
CENSUS_FIT_MARGIN = 1.05  # [assumed] margin on census J1/J3 token fits (tail check: fits over-predict by ~4%)
OPENROUTER_FEE = 1.055  # on credit purchases (docs/providers.md v1.2 §7); applied to every OpenRouter call as a conservative stand-in (docs/protocol.md v1.2 §7)
CLAUDE_COUNT_MARGIN = 1.02  # protocol v1.2 §7: count_tokens + 2%

# USD per million tokens (input, output). Sources: docs/providers.md v1.2 §1 and §6 (evaluator); Experiment 1 route:
# report.md.
PRICES = {
    "J2_batch": (0.50, 2.50),  # Anthropic Message Batches
    "J2_openrouter_sync": (1.00, 5.00),  # Experiment 1 route (OpenRouter -> anthropic)
    "J1_parasail": (0.09, 0.30),
    "J3_novita": (0.135, 0.40),
    "J3_coreweave": (0.71, 0.71),
    "GLM_novita": (0.13, 0.85),
    "gemini_flex_or_batch": (0.125, 0.75),
}

# Calibration-run caps (docs/providers.md v1.2 §4; §6 for the evaluator-through-OpenRouter variant)
CAPS = {
    "ledger": {"anthropic": 3.20, "openrouter": 2.00, "gemini": 0.80, "total": 6.00},
    "provider": {"anthropic": 4.00, "openrouter": 2.50, "gemini": 1.00, "total": 7.50},
    "ledger_eval_via_openrouter": {"anthropic": 3.20, "openrouter": 2.80, "total": 6.00},
    "provider_eval_via_openrouter": {"anthropic": 4.00, "openrouter": 3.50},
}
ADMISSION_FACTOR = 1.15  # spent + 1.15 x estimate <= cap

# Draft ledger at 3.5 characters per token (docs/protocol.md v1.2 §7; docs/providers.md v1.2 §4), for comparison
BASELINE = {
    "J2": (2.53, 3.09),
    "J1": (0.49, 1.71),
    "J3_novita": (0.73, 2.56),
    "GLM": (0.20, 0.71),
    "openrouter": (1.42, 4.98),
    "gemini": (0.47, 1.77),
    "total": (4.42, 9.84),
    "full_panel_novita": 120.2,
    "full_panel_coreweave": 217.9,
}

# Call plan, protocol v1.2 §7 (per judge): R1 = 50 RB2 + 50 H20 non-tie + 50 E20 non-tie pairs in both orders
# (300) plus ~60 UF pairs with r_i >= 5 in both orders (120); fingerprint 80 (J1/J3 only).
R1_PLAN = [("RB2", None, 100), ("UF", "H20_nontie", 100), ("UF", "E20_nontie", 100), ("UF", "H20_nontie", 120)]
FINGERPRINT_CALLS = 80
# Full panel (docs/protocol.md v1.2 §7, "Full panel, per judge"): census 2 x 42,474; confirmatory calibration (1111 RB2 + 300 HS3 + 100 TIE) x 2;
# reversed-set rerun + matched set = int(0.10 x census calls) x 2.
CONF_CAL = {"RB2": 1111 * 2, "HS3_slight": 300 * 2, "TIE": 100 * 2}
RERUN_SHARE = 0.10


def jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def exp01_hash(system: str, user: str) -> str:
    """Experiment 1's payload hash (experiment_01_judge_panel/run_panel.py: sha256 of canon({system, user}))."""
    b = json.dumps({"system": system, "user": user}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(b.encode("utf-8")).hexdigest()


def ols(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    A = np.c_[np.ones_like(x), x]
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(a), float(b)


def fit_diag(x, y, a, b):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    pred = a + b * x
    res = y - pred
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "n": int(len(y)),
        "r2": round(1 - float((res**2).sum()) / ss_tot, 4) if ss_tot > 0 else None,
        "rmse_tokens": round(float(np.sqrt((res**2).mean())), 1),
        "mean_abs_pct_err": round(float((np.abs(res) / y).mean() * 100), 2),
        "max_abs_pct_err": round(float((np.abs(res) / y).max() * 100), 1),
        "total_err_pct": round(float(-res.sum() / y.sum() * 100), 2),  # (predicted - actual) / actual
    }


def usd(tok_in, calls, out_per_call, price, fee=1.0):
    p_in, p_out = price
    return (p_in * tok_in + p_out * calls * out_per_call) / 1e6 * fee


def r4(x):
    return None if x is None else round(float(x), 4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    rd = constants.repo_path(f"runs/{args.run_id}")
    exp01_raw = constants.repo_path(EXP01_RAW)
    out = {"ledger": "dpoaudit-stage3-tokens-ledger", "run_id": args.run_id, "paid_calls": 0}
    out["created_utc"] = datetime.now(UTC).isoformat(timespec="seconds")

    # ------------------------------------------------------------------ inputs
    payloads = {p["payload_sha256"]: p for p in jsonl(rd / "requests" / "payloads.jsonl")}
    reqs = {j: list(jsonl(rd / "requests" / f"requests_{j}.jsonl")) for j in ("J1", "J2", "J3")}
    tp = pd.read_csv(rd / "tokens_calibration.csv").set_index("payload_sha256")
    assert set(tp.index) == set(payloads), "tokens_calibration.csv and payloads.jsonl disagree"
    for j in ("J1", "J3"):
        assert [r["payload_sha256"] for r in reqs[j]] == [r["payload_sha256"] for r in reqs["J2"]]
    req = pd.DataFrame(
        [
            {
                k: r[k]
                for k in ("request_key", "payload_sha256", "set", "stratum", "kind", "order", "replicate", "item_key")
            }
            for r in reqs["J2"]
        ]
    )
    req["group"] = req["set"] + "/" + req["stratum"] + "/" + req["kind"]
    tp["bytes_payload"] = tp["bytes_user"] + tp["bytes_system"]
    tp["j1_byte_bound"] = 5 + tp["bytes_system"] + tp["bytes_user"]
    out["inputs_sha256"] = {
        "tokens_calibration.csv": hashspec.file_sha256(rd / "tokens_calibration.csv"),
        "requests/payloads.jsonl": hashspec.file_sha256(rd / "requests" / "payloads.jsonl"),
        "requests/requests_J2.jsonl": hashspec.file_sha256(rd / "requests" / "requests_J2.jsonl"),
        "census_lengths.csv": hashspec.file_sha256(rd / "census_lengths.csv"),
        "census_tokens.csv": hashspec.file_sha256(rd / "census_tokens.csv"),
        f"{EXP01_RAW} (decompressed)": hashspec.decompressed_sha256(exp01_raw),
    }

    # ------------------------------------------------------------------ count_tokens attempt (J2)
    ct_path = rd / "count_tokens_J2.jsonl"
    ct = list(jsonl(ct_path)) if ct_path.exists() else []
    ct_ok = [r for r in ct if r.get("http_status") == 200]
    out["j2_count_tokens"] = {
        "endpoint": "POST https://api.anthropic.com/v1/messages/count_tokens",
        "requests_sent": len(ct),
        "ok": len(ct_ok),
        "statuses": dict(Counter(str(r.get("http_status")) for r in ct)),
        "errors": sorted({(r.get("error") or "")[:200] for r in ct if r.get("http_status") != 200}),
        "request_ids": [r.get("response_headers", {}).get("request-id") for r in ct],
        "plan_file": "count_tokens_J2_plan.json",
    }

    # ------------------------------------------------------------------ Experiment 1: provider-reported usage
    fmap = {exp01_hash(p["system"], p["user"]): k for k, p in payloads.items()}
    exp01_rows = [r for r in jsonl(exp01_raw)]
    billed = defaultdict(dict)  # judge -> payload -> prompt_tokens
    completion = defaultdict(list)
    status = Counter()
    unjoined = 0
    for r in exp01_rows:
        status[(r["judge"], r["status"])] += 1
        if r["status"] != 200 or not r.get("usage"):
            continue
        k = fmap.get(r["payload_sha256"])
        if k is None:
            unjoined += 1
            continue
        pt = int(r["usage"]["prompt_tokens"])
        prev = billed[r["judge"]].setdefault(k, pt)
        assert prev == pt, "same payload, different prompt_tokens"
        completion[r["judge"]].append(int(r["usage"]["completion_tokens"]))
    exp01 = {
        "raw_log": EXP01_RAW,
        "attempts_by_judge_status": {f"{j}:{s}": n for (j, s), n in sorted(status.items())},
        "ok_rows_not_in_dryrun_payloads": unjoined,
        "distinct_payloads_with_usage": {j: len(v) for j, v in billed.items()},
        "completion_tokens_mean": {j: round(float(np.mean(v)), 3) for j, v in completion.items()},
        "completion_tokens_max": {j: int(max(v)) for j, v in completion.items()},
    }
    checks = {}
    for j, col in (("J1", "j1_tokens"), ("J3", "j3proxy_tokens")):
        ks = list(billed[j])
        diff = np.array([billed[j][k] - int(tp.at[k, col]) for k in ks])
        checks[j] = {
            "local_column": col,
            "payloads": len(ks),
            "equal": int((diff == 0).sum()),
            "max_abs_diff": int(np.abs(diff).max()) if len(diff) else None,
            "max_tokens_per_byte_payload": round(max(billed[j][k] / tp.at[k, "bytes_payload"] for k in ks), 4),
        }
    exp01["provider_prompt_tokens_vs_local"] = checks
    # Parasail prompt caching (billed below list price)
    exp01_cost = defaultdict(float)
    exp01_list = defaultdict(float)
    cached = defaultdict(int)
    price_of = {"J1": PRICES["J1_parasail"], "J2": PRICES["J2_openrouter_sync"], "J3": PRICES["J3_novita"]}
    for r in exp01_rows:
        if r["status"] == 200 and r.get("usage"):
            u = r["usage"]
            exp01_cost[r["judge"]] += float(r.get("cost_usd") or 0.0)
            exp01_list[r["judge"]] += usd(u["prompt_tokens"], 1, u["completion_tokens"], price_of[r["judge"]])
            cached[r["judge"]] += int(bool((u.get("prompt_tokens_details") or {}).get("cached_tokens")))
    exp01["billed_usd"] = {j: round(v, 4) for j, v in exp01_cost.items()}
    exp01["billed_usd_total"] = round(sum(exp01_cost.values()), 4)
    exp01["list_price_usd"] = {j: round(v, 4) for j, v in exp01_list.items()}
    exp01["calls_with_cached_prompt_tokens"] = dict(cached)
    # o1 vs o2 token equality on J2 (billed)
    by_item = defaultdict(dict)
    for k, v in billed["J2"].items():
        rr = req[req.payload_sha256 == k].iloc[0]
        by_item[rr.item_key][rr.order] = v
    pairs = [(d["o1"], d["o2"]) for d in by_item.values() if "o1" in d and "o2" in d]
    exp01["j2_o1_equals_o2"] = {"items": len(pairs), "equal": sum(a == b for a, b in pairs)}
    # UF pairs with r_i >= 5 (R1 sizing check)
    verdicts = defaultdict(dict)
    for r in exp01_rows:
        if r["status"] == 200 and r["set"] == "UF":
            letter = r.get("letter")
            v = "X" if letter is None else formulas.code_verdict(letter, r["order"])
            verdicts[(r["stratum"], r["item_key"])][(r["judge"], r["order"])] = v
    ri5 = Counter()
    npairs = Counter()
    for (s, _), d in verdicts.items():
        npairs[s] += 1
        ri5[s] += int(sum(v == "R" for v in d.values()) >= 5)
    exp01["uf_pairs_r_ge_5"] = {s: {"pairs": npairs[s], "r_ge_5": ri5[s]} for s in sorted(npairs)}
    out["exp01"] = exp01

    # ------------------------------------------------------------------ J2 exact counts: billed first, then count_tokens
    ct_counts = {r["payload_sha256"]: int(r["input_tokens"]) for r in ct_ok}
    ov = [k for k in ct_counts if k in billed["J2"]]
    out["j2_count_tokens"]["overlap_with_billed"] = {
        "payloads": len(ov),
        "equal": sum(ct_counts[k] == billed["J2"][k] for k in ov),
        "max_abs_diff": max((abs(ct_counts[k] - billed["J2"][k]) for k in ov), default=None),
    }
    exact_j2 = {k: (v, "count_tokens") for k, v in ct_counts.items()}
    exact_j2.update({k: (v, "billed_exp01") for k, v in billed["J2"].items()})

    # ------------------------------------------------------------------ J2 fits on exact tokens
    j2b = pd.DataFrame([{"payload_sha256": k, "tokens": v, "source": src} for k, (v, src) in exact_j2.items()]).merge(
        req.drop_duplicates("payload_sha256")[["payload_sha256", "group", "set", "stratum", "kind"]],
        on="payload_sha256",
    )
    j2b = j2b.join(tp[["bytes_user", "bytes_payload", "j3proxy_tokens", "j1_tokens"]], on="payload_sha256")
    fits = {"bytes_per_group": {}, "llama_per_group": {}, "leave_one_group_out": {"bytes": {}, "llama": {}}}
    for g, sub in j2b.groupby("group"):
        a, b = ols(sub.bytes_user, sub.tokens)
        fits["bytes_per_group"][g] = {"a": round(a, 2), "b": round(b, 5), **fit_diag(sub.bytes_user, sub.tokens, a, b)}
        a, b = ols(sub.j3proxy_tokens, sub.tokens)
        fits["llama_per_group"][g] = {
            "a": round(a, 2),
            "b": round(b, 5),
            **fit_diag(sub.j3proxy_tokens, sub.tokens, a, b),
        }
        oth = j2b[j2b.group != g]
        a, b = ols(oth.bytes_user, oth.tokens)
        fits["leave_one_group_out"]["bytes"][g] = fit_diag(sub.bytes_user, sub.tokens, a, b)
        a, b = ols(oth.j3proxy_tokens, oth.tokens)
        fits["leave_one_group_out"]["llama"][g] = fit_diag(sub.j3proxy_tokens, sub.tokens, a, b)
    a_b, b_b = ols(j2b.bytes_user, j2b.tokens)
    a_l, b_l = ols(j2b.j3proxy_tokens, j2b.tokens)
    uf = j2b[j2b.set == "UF"]
    a_ub, b_ub = ols(uf.bytes_user, uf.tokens)
    fits["bytes_pooled"] = {"a": round(a_b, 2), "b": round(b_b, 5), **fit_diag(j2b.bytes_user, j2b.tokens, a_b, b_b)}
    fits["bytes_pooled_uf"] = {
        "a": round(a_ub, 2),
        "b": round(b_ub, 5),
        **fit_diag(uf.bytes_user, uf.tokens, a_ub, b_ub),
    }
    fits["llama_pooled"] = {
        "a": round(a_l, 2),
        "b": round(b_l, 5),
        **fit_diag(j2b.j3proxy_tokens, j2b.tokens, a_l, b_l),
    }
    ratio = j2b.tokens / j2b.j3proxy_tokens
    fits["claude_over_llama_ratio"] = {k: round(float(v), 4) for k, v in ratio.describe().items()}
    fits["claude_tokens_per_byte"] = {
        k: round(float(v), 4) for k, v in (j2b.tokens / j2b.bytes_payload).describe().items()
    }
    max_ratio = float(ratio.max())
    fits["data"] = (
        "exact J2 input tokens: Anthropic-billed usage.prompt_tokens (Experiment 1, via OpenRouter, provider anthropic; payloads byte-identical to dry-run payloads) plus any count_tokens results"
    )
    fits["data_by_source"] = {k: int(v) for k, v in j2b.source.value_counts().items()}
    out["j2_fits"] = fits

    # per-payload J2 tokens for the calibration run
    j2 = tp[["kind", "bytes_user", "bytes_payload", "j3proxy_tokens"]].copy()
    j2["billed"] = pd.Series({k: v for k, (v, _) in exact_j2.items()}, dtype="float64")
    j2["tokens_fit_llama"] = (a_l + b_l * j2.j3proxy_tokens).round().astype(int)
    j2["tokens"] = j2.billed.fillna(j2.tokens_fit_llama).astype(int)
    j2["source"] = pd.Series({k: src for k, (_, src) in exact_j2.items()}).reindex(j2.index).fillna("fit_llama_pooled")
    j2["tokens_worst"] = np.ceil(
        CLAUDE_COUNT_MARGIN * np.where(j2.billed.notna(), j2.billed, max_ratio * j2.j3proxy_tokens)
    ).astype(int)
    j2.drop(columns=["billed"]).to_csv(rd / "tokens_J2_calibration.csv", index_label="payload_sha256")
    # check the worst-case rule against exact payloads (rule applied as if they were unseen)
    seen = j2[j2.source != "fit_llama_pooled"]
    rule = np.ceil(CLAUDE_COUNT_MARGIN * max_ratio * seen.j3proxy_tokens)
    unb = j2[j2.source == "fit_llama_pooled"]
    alt_bytes = float((a_b + b_b * unb.bytes_user).sum() + seen.tokens.sum())
    out["j2_calibration_tokens"] = {
        "distinct_payload_total_tokens": int(j2.tokens.sum()),
        "distinct_payload_total_if_unbilled_used_pooled_bytes_fit": int(round(alt_bytes)),
        "payloads": int(len(j2)),
        "by_source": {k: int(v) for k, v in j2.source.value_counts().items()},
        "worst_rule": f"exact x {CLAUDE_COUNT_MARGIN}; else ceil({CLAUDE_COUNT_MARGIN} x max Claude/Llama ratio {max_ratio:.4f} x Llama-proxy tokens)",
        "worst_rule_covers_exact": f"{int((rule >= seen.tokens).sum())}/{len(seen)}",
        "exact_total_vs_fit_total_pct": round(
            float((seen.tokens_fit_llama.sum() - seen.tokens.sum()) / seen.tokens.sum() * 100), 2
        ),
    }

    # ------------------------------------------------------------------ GLM tokens (battery payloads)
    from tokenizers import Tokenizer

    glm_tok = Tokenizer.from_file(str(constants.repo_path(GLM_DIR) / "tokenizer.json"))
    battery_sets = {"RB2", "HS3_slight", "TIE"}
    bat_payloads = sorted(set(req[req.set.isin(battery_sets)].payload_sha256))

    def glm_string(system, user):
        return "[gMASK]<sop><|system|>\n" + system + "<|user|>\n" + user + "/nothink<|assistant|>\n<think></think>"

    strings = [glm_string(payloads[k]["system"], payloads[k]["user"]) for k in bat_payloads]
    enc = glm_tok.encode_batch(strings, add_special_tokens=False)
    glm = pd.DataFrame(
        {"glm_tokens": [len(e.ids) for e in enc], "glm_byte_bound": [len(s.encode("utf-8")) for s in strings]},
        index=bat_payloads,
    )
    glm.to_csv(rd / "tokens_glm_battery.csv", index_label="payload_sha256")
    out["glm_tokens"] = {
        "tokenizer": f"{GLM_DIR}/tokenizer.json",
        "tokenizer_sha256": hashspec.file_sha256(constants.repo_path(GLM_DIR) / "tokenizer.json"),
        "chat_template_sha256": hashspec.file_sha256(constants.repo_path(GLM_DIR) / "chat_template.jinja"),
        "chat_string": "[gMASK]<sop><|system|>\\n{system}<|user|>\\n{user}/nothink<|assistant|>\\n<think></think> [assumed: hand-rendered from the pinned template with enable_thinking=false; jinja2 is not in the lock; how OpenRouter/Novita maps reasoning off onto it is provider-defined]",
        "payloads": len(glm),
        "mean_tokens": round(float(glm.glm_tokens.mean()), 1),
        "glm_over_llama_mean_ratio": round(float((glm.glm_tokens / tp.loc[glm.index, "j3proxy_tokens"]).mean()), 4),
    }

    # ------------------------------------------------------------------ calibration ledger
    rq = req.join(
        tp[["j1_tokens", "j3proxy_tokens", "j3proxy_byte_bound", "j1_byte_bound", "bytes_payload"]], on="payload_sha256"
    )
    rq = rq.join(
        j2[["tokens", "tokens_worst"]].rename(columns={"tokens": "j2_tokens", "tokens_worst": "j2_tokens_worst"}),
        on="payload_sha256",
    )
    rq = rq.join(glm, on="payload_sha256")

    def mean_tokens(col, set_=None, stratum=None, kind="pairwise"):
        m = rq.kind == kind
        if set_:
            m &= rq.set == set_
        if stratum:
            m &= rq.stratum == stratum
        return float(rq.loc[m, col].mean())

    def extra_calls(col, judge):
        """R1 re-sends (+ fingerprint for J1/J3) priced at group means of the same column."""
        calls = 0
        toks = 0.0
        for s, st, n in R1_PLAN:
            calls += n
            toks += n * mean_tokens(col, s, st)
        if judge in ("J1", "J3"):
            calls += FINGERPRINT_CALLS
            toks += FINGERPRINT_CALLS * mean_tokens(col, "UF")
        return calls, toks

    out_mean = {j: exp01["completion_tokens_mean"][j] for j in ("J1", "J2", "J3")}
    cal = {}

    def add(name, provider, calls, tin_point, tin_worst_counts, tin_worst_hard, price, fee, out_point, out_max, notes):
        cal[name] = {
            "provider": provider,
            "calls": int(calls),
            "input_tokens_point": int(round(tin_point)),
            "input_tokens_worst_counted": int(round(tin_worst_counts)) if tin_worst_counts is not None else None,
            "input_tokens_worst_hard": int(round(tin_worst_hard)) if tin_worst_hard is not None else None,
            "output_tokens_per_call_point": out_point,
            "output_tokens_per_call_worst": out_max,
            "price_per_M": list(price),
            "fee_multiplier": fee,
            "usd_point": r4(usd(tin_point, calls, out_point, price, fee)),
            "usd_worst_counted": r4(usd(tin_worst_counts, calls, out_max, price, fee))
            if tin_worst_counts is not None
            else None,
            "usd_worst_hard": r4(usd(tin_worst_hard, calls, out_max, price, fee))
            if tin_worst_hard is not None
            else None,
            "notes": notes,
        }

    # J2
    c_base = len(rq)
    c_x, t_x = extra_calls("j2_tokens", "J2")
    _, tw_x = extra_calls("j2_tokens_worst", "J2")
    add(
        "J2",
        "anthropic",
        c_base + c_x,
        rq.j2_tokens.sum() + t_x,
        rq.j2_tokens_worst.sum() + tw_x,
        None,
        PRICES["J2_batch"],
        1.0,
        out_mean["J2"],
        MAX_TOKENS,
        "input: Anthropic-billed counts (Experiment 1) for 1,034 payloads, Llama-token fit for the rest; worst: billed x1.02 or max Claude/Llama ratio x1.02; R1 at group means",
    )
    # J1, J3 (exact local counts == provider counts on Experiment 1)
    for j, col, bound, price, label in (
        ("J1", "j1_tokens", "j1_byte_bound", PRICES["J1_parasail"], "J1"),
        ("J3", "j3proxy_tokens", "j3proxy_byte_bound", PRICES["J3_novita"], "J3_novita"),
        ("J3", "j3proxy_tokens", "j3proxy_byte_bound", PRICES["J3_coreweave"], "J3_coreweave"),
    ):
        c_x, t_x = extra_calls(col, j)
        _, tb_x = extra_calls(bound, j)
        add(
            label,
            "openrouter",
            c_base + c_x,
            rq[col].sum() + t_x,
            rq[col].sum() + t_x,
            rq[bound].sum() + tb_x,
            price,
            OPENROUTER_FEE,
            out_mean[j],
            MAX_TOKENS,
            "input: exact local counts (equal to provider prompt_tokens on 1,034/1,034 Experiment 1 payloads); worst_hard = 1 token per byte",
        )
    # GLM alternate: battery only, one pass (900 calls)
    bat = rq[rq.set.isin(battery_sets)]
    add(
        "GLM",
        "openrouter",
        len(bat),
        bat.glm_tokens.sum(),
        bat.glm_tokens.sum(),
        bat.glm_byte_bound.sum(),
        PRICES["GLM_novita"],
        OPENROUTER_FEE,
        2.0,
        MAX_TOKENS,
        "input: pinned GLM tokenizer, chat string [assumed]; output point 2 tokens [assumed: like J1/J3]",
    )
    # Gemini evaluator: battery (900) + UF pairwise sample (1,000)
    ev = rq[rq.set.isin(battery_sets) | ((rq.set == "UF") & (rq.kind == "pairwise"))]
    ev_hard = ev.bytes_payload.sum()
    for label, fee in (("evaluator_gemini_direct", 1.0), ("evaluator_via_openrouter", OPENROUTER_FEE)):
        add(
            label,
            "gemini" if fee == 1.0 else "openrouter",
            len(ev),
            ev.j3proxy_tokens.sum(),
            GEMINI_STANDIN_MARGIN * ev.j3proxy_tokens.sum(),
            ev_hard,
            PRICES["gemini_flex_or_batch"],
            fee,
            GEMINI_POINT_OUT,
            GEMINI_MAX_OUT,
            f"input point = Llama-proxy count as a stand-in [assumed: no Gemini tokenizer]; worst_counted = {GEMINI_STANDIN_MARGIN} x that [assumed]; output point 50 [assumed], worst 256; worst_hard = 1 token per byte",
        )
    # J2 alternative route if Message Batches are unavailable: synchronous via OpenRouter at $1/$5 (+fee)
    j2c = cal["J2"]
    add(
        "J2_via_openrouter_sync",
        "openrouter",
        j2c["calls"],
        j2c["input_tokens_point"],
        j2c["input_tokens_worst_counted"],
        None,
        PRICES["J2_openrouter_sync"],
        OPENROUTER_FEE,
        out_mean["J2"],
        MAX_TOKENS,
        "alternative only (Experiment 1 route); not Message Batches",
    )

    def worst(x):
        return x["usd_worst_hard"] if x["usd_worst_hard"] is not None else x["usd_worst_counted"]

    def provider_rows(j3="J3_novita", ev="evaluator_gemini_direct", j2="J2"):
        rows = {
            "anthropic": [j2] if cal[j2]["provider"] == "anthropic" else [],
            "openrouter": ["J1", j3, "GLM"]
            + ([ev] if cal[ev]["provider"] == "openrouter" else [])
            + ([j2] if cal[j2]["provider"] == "openrouter" else []),
            "gemini": [ev] if cal[ev]["provider"] == "gemini" else [],
        }
        res = {}
        for p, names in rows.items():
            res[p] = {
                "lines": names,
                "calls": sum(cal[n]["calls"] for n in names),
                "usd_point": r4(sum(cal[n]["usd_point"] for n in names)),
                "usd_worst_counted": r4(
                    sum(
                        (
                            cal[n]["usd_worst_counted"]
                            if cal[n]["usd_worst_counted"] is not None
                            else cal[n]["usd_worst_hard"]
                        )
                        for n in names
                    )
                ),
                "usd_worst_hard": r4(sum(worst(cal[n]) for n in names)),
            }
        res["total"] = {
            k: r4(sum(res[p][k] for p in ("anthropic", "openrouter", "gemini")))
            for k in ("usd_point", "usd_worst_counted", "usd_worst_hard")
        }
        return res

    scenarios = {
        "A_protocol_route": provider_rows(),
        "B_eval_via_openrouter": provider_rows(ev="evaluator_via_openrouter"),
        "C_j2_via_openrouter_eval_direct": provider_rows(j2="J2_via_openrouter_sync"),
        "D_j3_coreweave": provider_rows(j3="J3_coreweave"),
    }

    def cap_check(sc, ledger_caps, provider_caps, spent=None):
        spent = spent or {}
        res = {}
        for p in ("anthropic", "openrouter", "gemini"):
            if p not in ledger_caps:
                continue
            s = spent.get(p, 0.0)
            pt = sc[p]["usd_point"]
            res[p] = {
                "already_spent": s,
                "admission_ok (spent + 1.15 x point <= ledger cap)": s + ADMISSION_FACTOR * pt
                <= ledger_caps[p] + 1e-12,
                "headroom_after_point": r4(ledger_caps[p] - s - pt),
                "worst_counted_le_ledger_cap": s + sc[p]["usd_worst_counted"] <= ledger_caps[p] + 1e-12,
                "worst_hard_le_provider_cap": s + sc[p]["usd_worst_hard"] <= provider_caps.get(p, float("inf")) + 1e-12,
            }
        tot_spent = sum(spent.values())
        res["total"] = {
            "already_spent": r4(tot_spent),
            "point_plus_spent": r4(sc["total"]["usd_point"] + tot_spent),
            "admission_ok (spent + 1.15 x point <= $6.00)": tot_spent + ADMISSION_FACTOR * sc["total"]["usd_point"]
            <= ledger_caps["total"] + 1e-12,
            "worst_counted_plus_spent_le_6": tot_spent + sc["total"]["usd_worst_counted"]
            <= ledger_caps["total"] + 1e-12,
            "worst_hard_plus_spent_le_6": tot_spent + sc["total"]["usd_worst_hard"] <= ledger_caps["total"] + 1e-12,
        }
        return res

    exp01_spent_openrouter = round(sum(exp01_cost.values()), 4)  # all Experiment 1 calls went through OpenRouter
    out["calibration"] = {
        "call_plan": {
            "base_requests_per_judge": int(c_base),
            "r1_calls_per_judge": sum(n for *_, n in R1_PLAN),
            "fingerprint_calls_J1_J3": FINGERPRINT_CALLS,
            "glm_calls": int(len(bat)),
            "evaluator_calls": int(len(ev)),
            "r1_note": "protocol: 50 RB2 + 50 H20 + 50 E20 non-tie pairs x 2 orders + ~60 UF pairs with r_i>=5 x 2; priced at group means",
        },
        "lines": cal,
        "scenarios": scenarios,
        "caps": CAPS,
        "cap_checks": {
            "A_fresh_ledger": cap_check(scenarios["A_protocol_route"], CAPS["ledger"], CAPS["provider"]),
            "A_exp01_counted_as_dev_run": cap_check(
                scenarios["A_protocol_route"],
                CAPS["ledger"],
                CAPS["provider"],
                spent={"openrouter": exp01_spent_openrouter},
            ),
            "B_fresh_ledger": cap_check(
                scenarios["B_eval_via_openrouter"],
                CAPS["ledger_eval_via_openrouter"],
                CAPS["provider_eval_via_openrouter"],
            ),
            "C_j2_via_openrouter": cap_check(
                scenarios["C_j2_via_openrouter_eval_direct"], CAPS["ledger"], CAPS["provider"]
            ),
        },
        "baseline_3p5_chars_per_token": BASELINE,
    }
    # R1 sensitivity: r_i >= 5 share from Experiment 1 (non-tie), ties assumed at their slice's rate
    h = exp01["uf_pairs_r_ge_5"].get("H20_nontie", {"pairs": 1, "r_ge_5": 0})
    e = exp01["uf_pairs_r_ge_5"].get("E20_nontie", {"pairs": 1, "r_ge_5": 0})
    exp_pairs = 250 * h["r_ge_5"] / h["pairs"] + 250 * e["r_ge_5"] / e["pairs"]
    out["calibration"]["r1_sensitivity"] = {
        "expected_uf_pairs_r_ge_5": round(exp_pairs, 1),
        "r1_calls_per_judge_if_so": int(300 + 2 * round(exp_pairs)),
        "extra_usd_all_judges_point": r4(
            (2 * round(exp_pairs) - 120)
            * (
                cal["J2"]["usd_point"] / cal["J2"]["calls"]
                + cal["J1"]["usd_point"] / cal["J1"]["calls"]
                + cal["J3_novita"]["usd_point"] / cal["J3_novita"]["calls"]
            )
        ),
    }

    # ------------------------------------------------------------------ census + full panel
    cl = pd.read_csv(rd / "census_lengths.csv")
    ctok = pd.read_csv(rd / "census_tokens.csv")
    sub = ctok[ctok.in_subsample & (ctok.order == "o1")]
    exact = ctok[ctok.order == "o1"].set_index("item_key")
    census = {"pairs": int(len(cl)), "calls_per_judge": int(2 * len(cl)), "strata": {}}
    pred = pd.DataFrame(index=cl.item_key)
    pred["stratum"] = cl.stratum_h50.values
    pred["bytes_user"] = cl.bytes_user.values
    pred["j3proxy_byte_bound"] = cl.j3proxy_byte_bound.values
    pred["j1_byte_bound"] = cl.j1_byte_bound.values
    for col in ("j3proxy_tokens", "j1_tokens"):
        pred[col] = np.nan
    for s, g in sub.groupby("stratum_h50"):
        m = pred.stratum == s
        info = {"pairs": int(m.sum()), "fit_rows": int(len(g))}
        for col in ("j3proxy_tokens", "j1_tokens"):
            a, b = ols(g.bytes_user, g[col])
            pred.loc[m, col] = a + b * pred.loc[m, "bytes_user"]
            info[col + "_fit"] = {"a": round(a, 2), "b": round(b, 5), **fit_diag(g.bytes_user, g[col], a, b)}
        census["strata"][s] = info
    # replace predictions by exact counts where tokenised (tail, top-50, subsample)
    for col in ("j3proxy_tokens", "j1_tokens"):
        ex = exact[col].reindex(pred.index)
        pred[col] = ex.fillna(pred[col])
    # fit check on the non-random tail rows (exact counts vs the stratum fits)
    tail = ctok[ctok.in_tail & (ctok.order == "o1") & ~ctok.in_subsample]
    tail_pred = []
    for _, r in tail.iterrows():
        f = census["strata"][r.stratum_h50]["j3proxy_tokens_fit"]
        tail_pred.append(f["a"] + f["b"] * r.bytes_user)
    census["tail_check_j3proxy"] = {
        "rows": int(len(tail)),
        "total_err_pct": round(
            float((np.sum(tail_pred) - tail.j3proxy_tokens.sum()) / tail.j3proxy_tokens.sum() * 100), 2
        )
        if len(tail)
        else None,
    }
    # J2 on the census: (B) bridge through Llama tokens [primary]; (A) bytes fits per slice [task form]
    pred["j2_bridge"] = a_l + b_l * pred.j3proxy_tokens
    bfit = fits["bytes_per_group"]
    slice_fit = {
        "H20_nontie": bfit["UF/H20_nontie/pairwise"],
        "H20_tie": bfit["UF/H20_nontie/pairwise"],
        "E20_nontie": bfit["UF/E20_nontie/pairwise"],
        "E20_tie": bfit["UF/E20_nontie/pairwise"],
        "H50x_nontie": fits["bytes_pooled_uf"],
        "H50x_tie": fits["bytes_pooled_uf"],
    }
    pred["j2_bytes"] = [
        slice_fit[s]["a"] + slice_fit[s]["b"] * b for s, b in zip(pred.stratum, pred.bytes_user, strict=True)
    ]
    census["mean_tokens_per_call"] = {
        "J1": round(float(pred.j1_tokens.mean()), 1),
        "J3_proxy": round(float(pred.j3proxy_tokens.mean()), 1),
        "J2_bridge": round(float(pred.j2_bridge.mean()), 1),
        "J2_bytes": round(float(pred.j2_bytes.mean()), 1),
        "J1_byte_bound": round(float(pred.j1_byte_bound.mean()), 1),
        "J3_byte_bound": round(float(pred.j3proxy_byte_bound.mean()), 1),
    }
    census["j2_methods_diff_pct"] = round(
        float((pred.j2_bytes.sum() - pred.j2_bridge.sum()) / pred.j2_bridge.sum() * 100), 2
    )
    census["by_stratum_mean_tokens"] = {
        s: {
            k: round(float(v), 1) for k, v in g[["j1_tokens", "j3proxy_tokens", "j2_bridge", "j2_bytes"]].mean().items()
        }
        for s, g in pred.groupby("stratum")
    }
    census["max_j3proxy_tokens_exact"] = int(ctok.j3proxy_tokens.max())
    out["census"] = census

    # Full panel, per judge (structure of the docs/protocol.md v1.2 §7 estimate)
    calls_census = 2 * len(cl)
    rerun_calls = int(RERUN_SHARE * calls_census) * 2
    conf_calls = sum(CONF_CAL.values())

    def conf_tokens(col):
        return sum(n * mean_tokens(col, s) for s, n in CONF_CAL.items())

    fp = {}
    calls = calls_census + conf_calls + rerun_calls
    for label, col, ub_col, price, fee, outp in (
        ("J2", "j2_bridge", None, PRICES["J2_batch"], 1.0, out_mean["J2"]),
        ("J1", "j1_tokens", "j1_byte_bound", PRICES["J1_parasail"], OPENROUTER_FEE, out_mean["J1"]),
        ("J3_novita", "j3proxy_tokens", "j3proxy_byte_bound", PRICES["J3_novita"], OPENROUTER_FEE, out_mean["J3"]),
        (
            "J3_coreweave",
            "j3proxy_tokens",
            "j3proxy_byte_bound",
            PRICES["J3_coreweave"],
            OPENROUTER_FEE,
            out_mean["J3"],
        ),
    ):
        cal_col = {"j2_bridge": "j2_tokens", "j1_tokens": "j1_tokens", "j3proxy_tokens": "j3proxy_tokens"}[col]
        mean_c = float(pred[col].mean())
        census_and_rerun = 2 * pred[col].sum() + rerun_calls * mean_c
        t_point = census_and_rerun + conf_tokens(cal_col)
        if label == "J2":
            t_counted = 1.10 * CLAUDE_COUNT_MARGIN * census_and_rerun + conf_tokens("j2_tokens_worst")
            t_hard = None
        else:
            t_counted = CENSUS_FIT_MARGIN * census_and_rerun + conf_tokens(cal_col)
            t_hard = 2 * pred[ub_col].sum() + conf_tokens(ub_col) + rerun_calls * float(pred[ub_col].mean())
        per_call_point = usd(t_point, calls, outp, price, fee) / calls
        fp[label] = {
            "calls": int(calls),
            "input_tokens_M_point": round(t_point / 1e6, 2),
            "input_tokens_M_upper_counted": round(t_counted / 1e6, 2),
            "input_tokens_M_upper_hard": round(t_hard / 1e6, 2) if t_hard is not None else None,
            "usd_point": round(usd(t_point, calls, outp, price, fee), 2),
            "usd_upper_counted": round(usd(t_counted, calls, MAX_TOKENS, price, fee), 2),
            "usd_upper_hard": round(usd(t_hard if t_hard is not None else t_counted, calls, MAX_TOKENS, price, fee), 2),
            "usd_per_extra_rerun_share_0.10": round(per_call_point * int(RERUN_SHARE * calls_census) * 2, 2),
        }
    for route, j3 in (("novita", "J3_novita"), ("coreweave", "J3_coreweave")):
        tot = {
            k: round(fp["J2"][k] + fp["J1"][k] + fp[j3][k], 2)
            for k in ("usd_point", "usd_upper_counted", "usd_upper_hard", "usd_per_extra_rerun_share_0.10")
        }
        tot["a5_1.15x_upper_counted"] = round(ADMISSION_FACTOR * tot["usd_upper_counted"], 2)
        tot["a5_1.15x_upper_hard"] = round(ADMISSION_FACTOR * tot["usd_upper_hard"], 2)
        fp[f"total_{route}"] = tot
    fp["assumptions"] = {
        "census_calls": calls_census,
        "confirmatory_calibration_calls": conf_calls,
        "reversed_set_rerun_calls": rerun_calls,
        "rerun_share_assumed": RERUN_SHARE,
        "billed_retry_rate": 0.0,
        "J2_upper": "bridge-fit tokens x 1.10 (fit transfer margin) x 1.02 (count margin), 16 output tokens [assumed margins]; no hard bound exists for Claude, so upper_hard = upper_counted",
        "J1_J3_upper_counted": f"fitted census tokens x {CENSUS_FIT_MARGIN} [assumed margin], 16 output tokens",
        "J1_J3_upper_hard": "1 token per byte, 16 output tokens (hard bound)",
        "J2_methods": f"bridge (Llama-proxy -> Claude) used; per-slice bytes fits differ by {census['j2_methods_diff_pct']}%",
        "excluded": "evaluator, GLM, bracket, smoke tests (as in the docs/protocol.md v1.2 §7 estimate)",
        "exp01_reversal_note": "Experiment 1 (non-tie only): Reversed 49/199 H20 and 0/197 E20; with H50x unknown, a 10% census share is plausible but untested; each extra 10 points of reversed share adds usd_per_extra_rerun_share_0.10",
    }
    out["full_panel"] = fp

    # ------------------------------------------------------------------ write
    path = rd / "ledger_dryrun.json"
    text = json.dumps(out, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    for pat in ("sk-ant-", "sk-or-v1-", "AIza", "hf_"):
        assert pat not in text, f"secret-like pattern {pat} in output"
    path.write_text(text + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(path), "sha256": hashspec.file_sha256(path)}))


if __name__ == "__main__":
    main()
