"""Preparation (S0) step 05: exact J2 (Claude) prompt-token counts ($0).

Covers a stratified subsample of the judge-panel calibration requests.

Calls Anthropic's free ``POST /v1/messages/count_tokens`` for at most 400 J2 requests of the dry run,
one request per second or slower. The body is the J2 request's own ``model``, ``system`` and
``messages`` (max_tokens and temperature are not accepted by count_tokens and do not affect input
tokens). No generation, no batch, nothing billed.

Subsample: distinct payloads grouped by (set, stratum, kind); each group gets
max(16, its proportional share of 400) (all of it if smaller), largest remainders fill the rest;
inside a group the first n by h('count-tokens-j2', request_key) are taken (hash sampling, no RNG).

Key rules (protocol, docs/providers.md v1.2 §4): the key is read only inside this process from the environment
variable ANTHROPIC_API_KEY, is sent only to api.anthropic.com, and is never printed, logged or written.
Every written line is checked for the key value and the write aborts if it is found.

Usage (from the repo root):
    nice .venv/bin/python experiment_01_judge_panel/prepare_count_tokens.py --run-id dryrun-2026-10-04 --plan   # offline
    nice .venv/bin/python experiment_01_judge_panel/prepare_count_tokens.py --run-id dryrun-2026-10-04 --send   # network (free endpoint)
Resumable: request_keys already counted (HTTP 200) in the output file are skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from datetime import UTC, datetime

from dpoaudit import constants, sampling

HOST = "https://api.anthropic.com"
PATH = "/v1/messages/count_tokens"
ANTHROPIC_VERSION = "2023-06-01"
PURPOSE = "count-tokens-j2"
TOTAL = 400
MIN_PER_GROUP = 16
MIN_INTERVAL_S = 1.05  # start-to-start; task cap is <= 1 request per second
SAFE_RESPONSE_HEADERS = ("request-id", "date", "retry-after")


def load_requests(run_dir):
    with open(run_dir / "requests" / "requests_J2.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def plan(reqs):
    """Stratified hash subsample over distinct payloads (first request per payload represents it)."""
    by_payload = {}
    for r in reqs:
        by_payload.setdefault(r["payload_sha256"], r)
    groups = defaultdict(list)
    for r in by_payload.values():
        groups[(r["set"], r["stratum"], r["kind"])].append(r)
    total_n = sum(len(v) for v in groups.values())
    # fixed minimum for small groups, proportional share for the rest (largest remainder)
    alloc = {}
    small = {g for g, v in groups.items() if len(v) * TOTAL / total_n < MIN_PER_GROUP}
    for g in small:
        alloc[g] = min(MIN_PER_GROUP, len(groups[g]))
    rest = TOTAL - sum(alloc.values())
    big = sorted(set(groups) - small)
    big_n = sum(len(groups[g]) for g in big)
    quotas = {g: rest * len(groups[g]) / big_n for g in big}
    for g in big:
        alloc[g] = min(len(groups[g]), math.floor(quotas[g]))
    left = TOTAL - sum(alloc.values())
    for g in sorted(big, key=lambda g: (-(quotas[g] - math.floor(quotas[g])), g))[:left]:
        alloc[g] += 1
    chosen = []
    for g in sorted(groups):
        ranked = sorted(groups[g], key=lambda r: sampling.h(PURPOSE, r["request_key"]))
        for r in ranked[: alloc[g]]:
            chosen.append(r)
    assert len(chosen) <= TOTAL, len(chosen)
    return chosen, {"/".join(g): {"distinct_payloads": len(groups[g]), "n": alloc[g]} for g in sorted(groups)}


def _scrub(text: str, key: str) -> str:
    return text.replace(key, "[REDACTED]") if key else text


def send(chosen, out_path):
    import httpx

    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("http_status") == 200:
                done.add(rec["request_key"])
    todo = [r for r in chosen if r["request_key"] not in done]
    print(json.dumps({"already_counted": len(done), "to_send": len(todo)}), flush=True)
    if not todo:
        return
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise SystemExit("ANTHROPIC_API_KEY is not set")
    headers = {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION, "content-type": "application/json"}
    n_ok = n_fail = 0
    last_start = 0.0
    with (
        httpx.Client(base_url=HOST, headers=headers, timeout=60.0, follow_redirects=False) as client,
        open(out_path, "a", encoding="utf-8") as out,
    ):
        for i, r in enumerate(todo):
            b = r["body"]
            body = {"model": b["model"], "system": b["system"], "messages": b["messages"]}
            rec = None
            for attempt in range(1, 6):
                wait = MIN_INTERVAL_S - (time.monotonic() - last_start)
                if wait > 0:
                    time.sleep(wait)
                last_start = time.monotonic()
                t = datetime.now(UTC).isoformat(timespec="seconds")
                try:
                    resp = client.post(PATH, json=body)
                    status = resp.status_code
                    hdr = {k: resp.headers.get(k) for k in SAFE_RESPONSE_HEADERS if resp.headers.get(k) is not None}
                    data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else None
                    err = None if status == 200 else _scrub(resp.text[:500], key)
                except Exception as e:  # transport error; never include request headers
                    status, hdr, data, err = -1, {}, None, _scrub(f"{type(e).__name__}: {e}"[:300], key)
                rec = {
                    "request_key": r["request_key"],
                    "payload_sha256": r["payload_sha256"],
                    "item_key": r["item_key"],
                    "set": r["set"],
                    "stratum": r["stratum"],
                    "kind": r["kind"],
                    "order": r["order"],
                    "bytes_user": len(b["messages"][0]["content"].encode("utf-8")),
                    "bytes_system": len(b["system"].encode("utf-8")),
                    "model": b["model"],
                    "anthropic_version": ANTHROPIC_VERSION,
                    "endpoint": PATH,
                    "http_status": status,
                    "attempt": attempt,
                    "input_tokens": (data or {}).get("input_tokens") if status == 200 else None,
                    "response_headers": hdr,
                    "error": err,
                    "t_utc": t,
                }
                if status == 200:
                    break
                if status in (429, 500, 502, 503, 504, 529, -1):
                    ra = hdr.get("retry-after")
                    backoff = float(ra) if ra and ra.replace(".", "", 1).isdigit() else 5.0 * 3 ** (attempt - 1)
                    line = json.dumps(rec, ensure_ascii=False, sort_keys=True)
                    if key in line:
                        raise SystemExit("key value found in an output line; aborting write")
                    out.write(line + "\n")
                    out.flush()
                    time.sleep(min(backoff, 120.0))
                    continue
                break  # 4xx other than 429: do not retry
            line = json.dumps(rec, ensure_ascii=False, sort_keys=True)
            if key in line:
                raise SystemExit("key value found in an output line; aborting write")
            out.write(line + "\n")
            out.flush()
            if rec["http_status"] == 200:
                n_ok += 1
            else:
                n_fail += 1
                print(json.dumps({"i": i, "status": rec["http_status"], "error": rec["error"]}), flush=True)
                if rec["http_status"] in (400, 401, 403, 404):
                    print("stopping: non-retryable error", flush=True)
                    break
            if (i + 1) % 25 == 0:
                print(json.dumps({"progress": i + 1, "ok": n_ok, "fail": n_fail}), flush=True)
    del key, headers
    print(json.dumps({"done": True, "ok": n_ok, "fail": n_fail}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true", help="write the subsample only (offline)")
    g.add_argument("--send", action="store_true", help="call count_tokens for the subsample")
    ap.add_argument("--limit", type=int, default=None, help="send at most this many (probe)")
    args = ap.parse_args()
    run_dir = constants.repo_path(f"runs/{args.run_id}")
    reqs = load_requests(run_dir)
    chosen, alloc = plan(reqs)
    plan_path = run_dir / "count_tokens_J2_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "purpose": PURPOSE,
                "total": len(chosen),
                "min_per_group": MIN_PER_GROUP,
                "allocation": alloc,
                "request_keys": [r["request_key"] for r in chosen],
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"subsample": len(chosen), "allocation": alloc}, indent=1), flush=True)
    if args.send:
        send(chosen[: args.limit] if args.limit else chosen, run_dir / "count_tokens_J2.jsonl")


if __name__ == "__main__":
    main()
