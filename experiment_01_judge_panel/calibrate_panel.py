"""Stage 1 of the judge-panel calibration (panel v2): build requests, send them, score them.

Subcommands (run from the repo root):
    build --stage 1a --run-id <id>                       # $0, no network: items, requests, manifest, cost estimate
    build --stage 1b --llama llama33 --run-id <id>       # $0, no network
    build --stage retest --source-run-id <1a id> --run-id <id>   # $0: 1a's main-prompt requests, replicate 2
    run --run-id <id> --cap 5.00 --approval <file> --i-understand-this-spends-money   # PAID
    score --run-id <1a id> [--run-id <1b id>] [--run-id <retest id>]                  # $0, reads raw logs

Outputs go to ``runs/<run_id>/`` (git-ignored): ``items.jsonl``, ``requests.jsonl``, ``manifest.json``,
``raw.jsonl`` (one line per attempt), ``ledger.jsonl`` and ``run_summary.json``. ``score`` writes
``results/stage1_summary.md`` and ``results/stage1_summary.json``.

``run`` refuses unless: the spend flag is passed; the tracked tree is clean; requests, prompts and constants
still match the manifest; the cap is at most the stage cap in ``constants.yaml``; an approval file from the
team matches the stage, run, cap and requests hash and has not expired. The OpenRouter key is read at run
time from ``OPENROUTER_API_KEY`` or ``/etc/secrets/open-router`` and never printed or logged. Create
``runs/KILL`` or ``runs/<run_id>/KILL`` to stop a run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

from dpoaudit import constants, openrouter, panel, panel_metrics, pipeline, prompts, sampling, tokcount
from dpoaudit.hashspec import canonical_json, file_sha256

HERE = Path(__file__).resolve().parent
RUNS = constants.REPO_ROOT / "runs"
SPEND_FLAG = "--i-understand-this-spends-money"
CODE_FILES = [
    "dpoaudit/openrouter.py",
    "dpoaudit/panel.py",
    "dpoaudit/panel_metrics.py",
    "dpoaudit/pipeline.py",
    "dpoaudit/prompts.py",
    "dpoaudit/render.py",
    "dpoaudit/parse.py",
    "dpoaudit/sampling.py",
    "dpoaudit/battery.py",
    "dpoaudit/formulas.py",
    "dpoaudit/constants.yaml",
    "experiment_01_judge_panel/calibrate_panel.py",
    "uv.lock",
]


def git_state() -> dict:
    """Commit and whether tracked files differ from it (untracked files are ignored)."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=constants.REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout

    return {
        "commit": git("rev-parse", "HEAD").strip(),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no").strip()),
    }


def write_jsonl(path: Path, rows: list[dict]) -> str:
    """Write canonical JSONL and return the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(canonical_json(r) + "\n")
    return file_sha256(path)


def stage_cap(stage: str) -> float | None:
    """The stage's cap in USD from ``constants.yaml`` (None when not set)."""
    s1 = constants.load()["stage1"]
    cap = {"1a": s1["stage_1a"]["cap_usd"], "1b": s1["stage_1b"]["cap_usd"], "retest": s1["retest"]["cap_usd"]}[stage]
    return None if cap is None else float(cap)


def prompt_hashes(panel_prompts: dict[str, prompts.Prompt]) -> dict[str, str]:
    """SHA-256 of every pinned prompt file."""
    return {k: p.sha256 for k, p in panel_prompts.items()}


# ------------------------------------------------------------------------------------------ build
def cmd_build(args: argparse.Namespace) -> int:
    """Build items, requests and the manifest for one stage; print counts and the cost estimate. No network."""
    run_dir = RUNS / args.run_id
    if (run_dir / "raw.jsonl").exists():
        sys.exit(f"{run_dir}/raw.jsonl exists: this run has sent calls and is never rebuilt; use a new --run-id")
    s1 = constants.load()["stage1"]
    pins = openrouter.load_pins()
    panel_prompts = prompts.load_panel_prompts()
    started = openrouter.utc_now()
    info: dict = {}
    if args.stage == "retest":
        if not args.source_run_id:
            sys.exit("--stage retest needs --source-run-id (the Stage 1a run)")
        src = RUNS / args.source_run_id
        source_requests = openrouter.read_jsonl(src / "requests.jsonl")
        requests = panel.retest_requests(source_requests, args.run_id, s1["retest"]["replicate"], args.models)
        items = openrouter.read_jsonl(src / "items.jsonl")
        used = {r["item_key"] for r in requests}
        item_rows = [it for it in items if it["item_key"] in used]
        info["source_run_id"] = args.source_run_id
        info["source_requests_sha256"] = file_sha256(src / "requests.jsonl")
        overlap = None
        battery_info = None
    else:
        bd = pipeline.sample_battery()
        jobs, selected = panel.stage_jobs(args.stage, bd.items)
        if args.stage == "1a":
            models = args.models or s1["stage_1a"]["models"]
        else:
            if args.llama not in s1["llama_candidates"]:
                sys.exit(f"--stage 1b needs --llama, one of {s1['llama_candidates']}")
            models = args.models or [*s1["fixed_judges"], args.llama]
        requests = panel.build_requests(args.run_id, args.stage, 1, jobs, models, panel_prompts, pins)
        used = {j.item.get("item_key") for j in jobs}
        battery_items = [it for it in bd.items if it["item_key"] in used and it["role"] == "primary"]
        item_rows = [
            panel.item_record(it)
            | {
                "in_padding": it["item_key"] in set(selected.get("padding", [])),
                "in_stage1b": it["item_key"] in set(selected.get("stage1b", [])),
            }
            for it in battery_items
        ]
        overlap = panel.experiment1_overlap(battery_items)
        special = sum(
            bool(tokcount.llama_special_strings(it[f]))
            for it in battery_items
            for f in ("instruction", "reference", "other")
        )
        battery_info = {
            "draws": bd.draws,
            "rb2": bd.rb2_info,
            "hs3": bd.hs3_info,
            "deviations": bd.deviations,
            "selected_keys": {k: v for k, v in selected.items() if k != "battery"},
            "llama_special_string_fields": special,
        }
        info["models"] = models
    # requests go out in hash order of their keys (protocol v1.2 §5, time confound)
    order = {k: i for i, k in enumerate(sampling.submit_order([r["request_key"] for r in requests]))}
    requests.sort(key=lambda r: order[r["request_key"]])
    files = {
        "items.jsonl": write_jsonl(run_dir / "items.jsonl", item_rows),
        "requests.jsonl": write_jsonl(run_dir / "requests.jsonl", requests),
    }
    counts = panel.count_table(requests)
    estimate = panel.estimate_cost(requests, pins)
    cap = stage_cap(args.stage)
    manifest = {
        "manifest": "judge-panel-calibration-stage1",
        "run_id": args.run_id,
        "stage": args.stage,
        "created_utc": started,
        "paid_calls": 0,
        "git": git_state(),
        "seed": constants.seed(),
        "constants_sha256": constants.constants_sha256(),
        "prompts_sha256": prompt_hashes(panel_prompts),
        "code_sha256": {p: file_sha256(constants.repo_path(p)) for p in CODE_FILES},
        "pins": constants.load()["panel_v2_judges"],
        "stage1_config": s1,
        **info,
        "battery": battery_info,
        "experiment1_overlap": overlap,
        "n_items": len(item_rows),
        "n_requests": len(requests),
        "counts": counts,
        "estimate": estimate,
        "stage_cap_usd": cap,
        "outputs_sha256": files,
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    print(f"Stage {args.stage}, run {args.run_id}: {len(item_rows)} items, {len(requests)} requests -> {run_dir}")
    print("\nRequests per model / prompt / condition / set:")
    for k, n in counts.items():
        print(f"  {k:55s} {n:6d}")
    print("\nCost estimate (USD, with the 5.5% fee):")
    for m, e in estimate["per_model"].items():
        print(
            f"  {m:12s} {e['requests']:5d} req  point {e['point_usd']:7.4f}  worst {e['worst_usd']:7.4f}  ({e['point_method']}; max {e['max_bytes']} bytes)"
        )
    print(
        f"  {'total':12s}            point {estimate['total_point_usd']:7.4f}  worst {estimate['total_worst_usd']:7.4f}"
    )
    if cap is None:
        print("  stage cap: not set in constants.yaml (the team sets it before this run)")
    else:
        verdict = "within" if 1.15 * estimate["total_point_usd"] <= cap else "ABOVE"
        print(
            f"  stage cap ${cap:.2f}: 1.15 x point = {1.15 * estimate['total_point_usd']:.4f} ({verdict}); worst case {'within' if estimate['total_worst_usd'] <= cap else 'above'} the cap (the ledger reserves worst case per call and releases it on settlement)"
        )
    if overlap:
        print(
            f"\nItems also in Experiment 1's sample: {overlap['overlap_total']} of {overlap['items']} {overlap['overlap_by_set']}"
        )
    if battery_info and battery_info["deviations"]:
        print("\nDeviations recorded in the manifest:")
        for d in battery_info["deviations"]:
            print(f"  - {d}")
    return 0


# ------------------------------------------------------------------------------------------ run
def check_approval(path: Path, manifest: dict, cap: float, requests_sha: str) -> None:
    """Refuse unless the team's approval file matches this stage, run, cap and requests, and is current.

    The file is JSON: ``{"stage", "run_id", "cap_usd", "requests_sha256", "approved_by", "expires_utc"}``;
    ``expires_utc`` is at most 24 h ahead (docs/providers.md v1.2 §4).
    """
    a = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    if a.get("stage") != manifest["stage"] or a.get("run_id") != manifest["run_id"]:
        problems.append("stage or run_id differs")
    if a.get("requests_sha256") != requests_sha:
        problems.append("requests_sha256 differs")
    if cap > float(a.get("cap_usd", 0)):
        problems.append("--cap is above the approved cap")
    if not a.get("approved_by"):
        problems.append("approved_by missing")
    now = dt.datetime.now(dt.UTC)
    try:
        exp = dt.datetime.fromisoformat(a["expires_utc"])
    except (KeyError, ValueError):
        problems.append("expires_utc missing or unreadable")
    else:
        if exp.tzinfo is None or exp <= now or exp - now > dt.timedelta(hours=24):
            problems.append("approval expired, not UTC, or more than 24 h ahead")
    if problems:
        sys.exit("approval refused: " + "; ".join(problems))


def cmd_run(args: argparse.Namespace) -> int:
    """Send a built stage's requests under the ledger guard. PAID: refuses without the explicit flag."""
    if not args.spend_ok:
        sys.exit(f"Refusing: `run` makes paid API calls. Pass {SPEND_FLAG} after the team's go-ahead.")
    run_dir = RUNS / args.run_id
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    requests_sha = file_sha256(run_dir / "requests.jsonl")
    if requests_sha != manifest["outputs_sha256"]["requests.jsonl"]:
        sys.exit("requests.jsonl changed since build")
    if constants.constants_sha256() != manifest["constants_sha256"]:
        sys.exit("constants.yaml changed since build: rebuild under a new run id")
    if prompt_hashes(prompts.load_panel_prompts()) != manifest["prompts_sha256"]:
        sys.exit("a prompt file changed since build")
    if git_state()["dirty"]:
        sys.exit("tracked files differ from the commit: commit first (protocol v1.2 §8)")
    stage_limit = stage_cap(manifest["stage"])
    if stage_limit is None:
        sys.exit(f"no cap set for stage {manifest['stage']} in constants.yaml")
    if args.cap > stage_limit:
        sys.exit(f"--cap {args.cap} is above the stage cap {stage_limit}")
    check_approval(Path(args.approval), manifest, args.cap, requests_sha)
    if manifest["stage"] == "retest":
        src_raw = openrouter.read_jsonl(RUNS / manifest["source_run_id"] / "raw.jsonl")
        if not src_raw:
            sys.exit("the source run has no raw log")
        last = max(dt.datetime.fromisoformat(r["t_end_utc"]) for r in src_raw)
        hours = constants.load()["stage1"]["retest"]["min_hours_after"]
        if dt.datetime.now(dt.UTC) - last < dt.timedelta(hours=hours):
            sys.exit(f"the retest must start at least {hours} h after the source run's last call ({last.isoformat()})")
    cfg = constants.load()["stage1"]["run"]
    pins = openrouter.load_pins()
    requests = openrouter.read_jsonl(run_dir / "requests.jsonl")
    ledger = openrouter.Ledger(run_dir / "ledger.jsonl", args.cap, kill_files=[RUNS / "KILL", run_dir / "KILL"])
    caller = openrouter.OpenRouterCaller(spend_ok=True, timeout_s=cfg["timeout_s"])
    log = openrouter.RawLog(run_dir / "raw.jsonl", secrets=caller.secrets)
    t0 = openrouter.utc_now()
    res = openrouter.dispatch(
        requests,
        pins,
        caller.post,
        ledger,
        log,
        workers=args.workers or cfg["workers"],
        max_attempts=cfg["max_attempts"],
    )
    summary = {
        "run_id": args.run_id,
        "started_utc": t0,
        "ended_utc": openrouter.utc_now(),
        "cap_usd": args.cap,
        **res.__dict__,
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 1 if res.halted else 0


# ------------------------------------------------------------------------------------------ score
def cmd_score(args: argparse.Namespace) -> int:
    """Score the raw logs of one or more runs; write the summary files and print the decision rules."""
    runs = Path(args.runs_dir)
    run_dirs = [runs / r for r in args.run_id]
    df = panel_metrics.load_verdicts(run_dirs)
    families = {k: p.family for k, p in openrouter.load_pins().items()}
    summary = panel_metrics.summarize(df, families)
    summary["inputs"] = {
        r: {
            f: (file_sha256(runs / r / f) if (runs / r / f).exists() else None) for f in ("requests.jsonl", "raw.jsonl")
        }
        for r in args.run_id
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage1_summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n", encoding="utf-8")
    (out_dir / "stage1_summary.md").write_text(panel_metrics.to_markdown(summary, args.run_id), encoding="utf-8")
    print(f"{len(df)} verdicts scored -> {out_dir}/stage1_summary.{{md,json}}")
    print(f"\nPrompt decision rule: {panel_metrics.PROMPT_RULE}")
    if "prompt_decision" in summary:
        print(f"Decision: {summary['prompt_decision']['decision']}")
    print(f"Llama choice (proposed rule): {summary.get('llama_choice', {}).get('suggestion')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build items, requests and manifest ($0, no network)")
    b.add_argument("--stage", choices=["1a", "1b", "retest"], required=True)
    b.add_argument("--run-id", required=True)
    b.add_argument("--llama", help="Stage 1b: the Llama judge chosen after Stage 1a")
    b.add_argument("--models", nargs="+", help="override the stage's models (e.g. retest only the chosen judges)")
    b.add_argument("--source-run-id", help="retest: the Stage 1a run whose requests are repeated")
    r = sub.add_parser("run", help="send the requests (PAID)")
    r.add_argument("--run-id", required=True)
    r.add_argument("--cap", type=float, required=True, help="ledger cap in USD, at most the stage cap")
    r.add_argument("--approval", required=True, help="the team's approval JSON for this run")
    r.add_argument("--workers", type=int)
    r.add_argument(SPEND_FLAG, dest="spend_ok", action="store_true")
    s = sub.add_parser("score", help="score raw logs ($0)")
    s.add_argument("--run-id", action="append", required=True, help="repeat for 1a, 1b and retest runs")
    s.add_argument("--out-dir", default=str(HERE / "results"))
    s.add_argument("--runs-dir", default=str(RUNS), help="folder holding the run folders (default: runs/)")
    args = ap.parse_args(argv)
    return {"build": cmd_build, "run": cmd_run, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
