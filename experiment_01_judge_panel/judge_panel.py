"""CLI for the Audit DPO judge panel: build, send and score the judge requests, and run the author audit.

Usage: .venv/bin/python experiment_01_judge_panel/judge_panel.py {build,run,score,audit-sheet,audit-score} --help
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import json
import math
import os
import re
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from secrets import token_hex

import pandas as pd

from audit_dpo import constants, pipeline, sampling, uf_source
from audit_dpo.hashspec import JSON, canonical_json, file_sha256
from panel import audit, build, config_sha256, load_config, openrouter, prompts, score

RUNS = constants.REPO_ROOT / "runs"
SPEND_FLAG = "--i-understand-this-spends-money"
RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}")
# These files decide what is sent, so a run refuses if any changed since its build.
SEND_CODE = [
    "audit_dpo/constants.py",
    "audit_dpo/constants.yaml",
    "audit_dpo/frame.py",
    "audit_dpo/hashspec.py",
    "audit_dpo/sampling.py",
    "experiment_01_judge_panel/config.yaml",
    "experiment_01_judge_panel/judge_panel.py",
    "experiment_01_judge_panel/panel/__init__.py",
    "experiment_01_judge_panel/panel/build.py",
    "experiment_01_judge_panel/panel/openrouter.py",
    "experiment_01_judge_panel/panel/parse.py",
    "experiment_01_judge_panel/panel/prompts.py",
]
CODE_FILES = [
    *SEND_CODE,
    "audit_dpo/pipeline.py",
    "audit_dpo/uf_source.py",
    "experiment_01_judge_panel/panel/agreement.py",
    "experiment_01_judge_panel/panel/audit.py",
    "experiment_01_judge_panel/panel/score.py",
    "uv.lock",
]
UNBLIND_HELP = "shows census results: pass it only after all three authors have returned their audit sheets"
VOLATILE = ("scored_utc", "code_sha256")  # summary fields a --check ignores


def utc_now() -> dt.datetime:
    """Return the current time in UTC."""
    return dt.datetime.now(dt.UTC)


def write_json(path: Path, obj: JSON) -> str:
    """Write indented JSON and return the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return file_sha256(path)


def write_jsonl(path: Path, rows: Sequence[build.RequestRow]) -> str:
    """Write canonical JSONL and return the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(canonical_json(r) + "\n")
    return file_sha256(path)


def write_csv(path: Path, df: pd.DataFrame) -> str:
    """Write a CSV with LF line ends and return the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return file_sha256(path)


def run_path(run_id: str) -> Path:
    """Return ``runs/<run_id>``, exiting on an id that is not letters, digits, '.', '-' and '_'."""
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id) or (RUNS / run_id).parent != RUNS:
        sys.exit(f"bad run id {run_id!r}: use letters, digits, '.', '-' and '_' only")
    return RUNS / run_id


def positive_usd(text: str) -> float:
    """Parse ``--cap`` as a finite number above 0."""
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError(f"--cap must be a finite number above 0, got {text!r}")
    return v


def read_manifest(run_dir: Path) -> dict[str, JSON]:
    """Load a run's ``manifest.json``, exiting if the run has not been built."""
    path = run_dir / "manifest.json"
    if not path.exists():
        sys.exit(f"{path} not found: build the run first")
    return json.loads(path.read_text(encoding="utf-8"))


def code_hashes(files: list[str]) -> dict[str, str]:
    """Return the SHA-256 of each repo file."""
    return {p: file_sha256(constants.repo_path(p)) for p in files}


def prompt_hashes(panel_prompts: dict[str, prompts.Prompt]) -> dict[str, str]:
    """Return the SHA-256 of each pinned prompt."""
    return {k: p.sha256 for k, p in panel_prompts.items()}


def raw_sha256(run_dir: Path) -> str | None:
    """Return the SHA-256 of a run's ``raw.jsonl``, or None before any call."""
    path = run_dir / "raw.jsonl"
    return file_sha256(path) if path.exists() else None


@contextlib.contextmanager
def paid_run_lock(runs_dir: Path) -> Iterator[None]:
    """Hold ``paid-run.lock`` so only one paid run of any id is active, exiting if another holds it."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(runs_dir / "paid-run.lock", os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(
                "another paid run is active (runs/paid-run.lock is held): wait for it, or stop it with a KILL file"
            )
        yield
    finally:
        os.close(fd)  # closing the descriptor releases the lock


def write_build(
    run_dir: Path,
    run_id: str,
    set_name: str,
    items: pd.DataFrame,
    texts: build.Texts,
    jobs: list[tuple[str, str, int]],
    extra: dict[str, JSON],
    inputs_info: dict[str, JSON],
) -> dict[str, JSON]:
    """Write a run's items, requests, manifest and approval template, and return the manifest.

    Each job is ``(item_key, prompt_id, replicate)``; ``extra`` holds set-specific manifest fields.

    Raises:
        SystemExit: If the run has already sent calls.
    """
    if (run_dir / "raw.jsonl").exists():
        sys.exit(f"{run_dir}/raw.jsonl exists: this run has sent calls and is never rebuilt; use a new --run-id")
    created = utc_now().isoformat(timespec="seconds")
    panel_prompts = prompts.load_panel_prompts()
    pins = openrouter.load_pins()
    judge_ids = build.judges()
    build.check_texts(items, texts)
    rows = build.build_requests(run_id, set_name, jobs, texts, panel_prompts, pins, judge_ids)
    part_of = dict(zip(items.item_key, items.part, strict=True))
    files = {
        "items.csv": write_csv(run_dir / "items.csv", items),
        "requests.jsonl": write_jsonl(run_dir / "requests.jsonl", rows),
    }
    estimate = build.estimate_cost(rows, pins)
    cfg = build.config()
    manifest = {
        "manifest": "judge-panel",
        "set": set_name,
        "run_id": run_id,
        "created_utc": created,
        "paid_calls": 0,
        "git": pipeline.git_state(CODE_FILES),
        "seed": constants.seed(),
        "constants_sha256": constants.constants_sha256(),
        "config_sha256": config_sha256(),
        "prompts_sha256": prompt_hashes(panel_prompts),
        "code_sha256": code_hashes(CODE_FILES),
        "pins": {k: v for k, v in load_config()["judges"].items() if k not in ("key_env", "key_file")},
        "judge_panel": cfg,
        "judges": judge_ids,
        "inputs": {k: v for k, v in inputs_info.items() if k != "frame_checks"},
        "frame": {k: inputs_info.get("frame_checks", {}).get(k) for k in ("strata",)},
        **extra,
        "counts": {
            "items": len(items),
            "items_by_part": {str(k): int(v) for k, v in items.part.value_counts().sort_index().items()},
            "ties_by_part": {str(k): int(v) for k, v in items[items.tie].part.value_counts().sort_index().items()},
            "collision_items": int(items.collision.sum()),
            "requests": len(rows),
            "requests_by_judge_prompt_order_part": build.count_table(rows, part_of),
        },
        "estimate_usd": estimate,
        "outputs_sha256": files,
        "environment": pipeline.environment(),
    }
    write_json(run_dir / "manifest.json", manifest)
    budget = cfg["run"]["budget_usd"][set_name]
    write_json(
        run_dir / "approval_template.json",
        {
            "set": set_name,
            "run_id": run_id,
            "requests_sha256": files["requests.jsonl"],
            "cap_usd": None,
            "approved_by": "",
            "expires_utc": "",
            "note": "Copy to approval.json and fill cap_usd, approved_by (who, when, in what words) and expires_utc "
            f"(ISO 8601 with +00:00, at most {cfg['run']['approval_max_hours']} h ahead). "
            f"Point estimate ${estimate['total_point_usd']:.2f}. Spending guide for this set: ${budget} "
            "(judge_panel.run.budget_usd in experiment_01_judge_panel/config.yaml). "
            f"The worst case, ${estimate['total_worst_usd']:.2f}, only adds up the ledger's per-call reservations; "
            "the point estimate is the expected cost. A run that reaches its cap stops cleanly and resumes after a new "
            "approval.",
        },
    )
    return manifest


def build_census(
    run_dir: Path, run_id: str, fr: pd.DataFrame, inputs_info: dict[str, JSON], annotations: pd.DataFrame
) -> dict[str, JSON]:
    """Build the census: every H50 and comparison-slice pair, every judge, both orders, the main prompt."""
    template = prompts.load_panel_prompts()[build.config()["prompt"]].text
    items, texts = build.census_items(fr, template, annotations)
    jobs = [(k, build.config()["prompt"], 1) for k in items.item_key]
    return write_build(run_dir, run_id, "census", items, texts, jobs, {}, inputs_info)


def census_state(
    source_dir: Path, accept_api_errors: bool = False
) -> tuple[pd.DataFrame, score.LogSummary, pd.DataFrame, dict[str, JSON]]:
    """Return a finished census's pair table, log summary, verdicts and manifest.

    Raises:
        SystemExit: If the folder is not a census run or has open requests.
    """
    m = read_manifest(source_dir)
    if m.get("set") != "census":
        sys.exit(f"{source_dir.name} is not a census run")
    verdicts, info = score.load_verdicts(source_dir)
    blocking = score.blocking_open(info, accept_api_errors)
    if blocking:
        sys.exit(
            f"the census {source_dir.name} is not complete: {blocking} requests are open {info['open_by_code']}; "
            "resume it with `run` (or pass --accept-api-errors if only API_ERROR finals are left after a resume)"
        )
    pairs = score.pair_table(score.load_items(source_dir), verdicts, m["judges"], m["judge_panel"]["flip_ties"])
    return pairs, info, verdicts, m


def check_rewordings() -> None:
    """Exit unless every wording-check prompt is pinned in ``panel_prompts``."""
    missing = [p for p in build.config()["wording_check"]["prompts"] if p not in prompts.load_panel_prompts()]
    if missing:
        sys.exit(
            f"the wording check has no rewordings yet: pin {', '.join(missing)} in panel_prompts (experiment_01_judge_panel/config.yaml)"
        )


def build_wording(
    run_dir: Path,
    run_id: str,
    source_dir: Path,
    fr: pd.DataFrame,
    inputs_info: dict[str, JSON],
    now: dt.datetime,
    accept_api_errors: bool = False,
) -> dict[str, JSON]:
    """Build the wording check from a finished census.

    Raises:
        SystemExit: If a rewording is not pinned, the census is not complete, or it ended less than
            ``min_hours_after_census`` ago.
    """
    check_rewordings()
    cfg = build.config()["wording_check"]
    pairs, info, _, census_m = census_state(source_dir, accept_api_errors)
    last = dt.datetime.fromisoformat(info["last_call_utc"])
    if now - last < dt.timedelta(hours=float(cfg["min_hours_after_census"])):
        sys.exit(
            f"the wording check starts at least {cfg['min_hours_after_census']} h after the census's last call ({info['last_call_utc']})"
        )
    flip_ties = census_m["judge_panel"]["flip_ties"]
    drawn, record = score.draw_wording(pairs, cfg["n"], build.config()["purposes"]["wording"], flip_ties)
    items = drawn[[*build.ITEM_COLUMNS, "census_status"]].copy()
    texts = build.texts_for(fr, items.item_key)
    jobs = [(k, p, 1) for k in items.item_key for p in cfg["prompts"]]
    jobs += [(k, build.config()["prompt"], int(cfg["rerun_replicate"])) for k in items.item_key]
    extra = {
        "source_run_id": source_dir.name,
        "source_requests_sha256": file_sha256(source_dir / "requests.jsonl"),
        "source_raw_sha256": raw_sha256(source_dir),
        "census_last_call_utc": info["last_call_utc"],
        "census_flip_ties": flip_ties,
        "accept_api_errors": bool(accept_api_errors),
        "unblinded": True,
        "draw": record,
    }
    return write_build(run_dir, run_id, "wording", items, texts, jobs, extra, inputs_info)


def print_build(manifest: dict[str, JSON], run_dir: Path) -> None:
    """Print a build's counts and cost estimate."""
    c, e = manifest["counts"], manifest["estimate_usd"]
    print(
        f"{manifest['set']} run {manifest['run_id']}: {c['items']} pairs {c['items_by_part']}, {c['requests']} requests -> {run_dir}"
    )
    flip_ties = manifest["judge_panel"]["flip_ties"]
    print(
        f"  score ties (judged; flipped when H50 and Reversed: {flip_ties}): {c['ties_by_part']}; "
        f"pairs with a tag collision: {c['collision_items']}"
    )
    if "draw" in manifest:
        print(
            "  drawn per census class: "
            + ", ".join(f"{k} {v['drawn']}/{v['requested']}" for k, v in manifest["draw"].items())
        )
    if manifest["git"].get("code_uncommitted"):
        print(
            f"  NOTE: {len(manifest['git']['code_uncommitted'])} code files are not committed as they are: `run` will refuse this build"
        )
    print("  cost estimate (USD, with the OpenRouter fee):")
    for j, m in e["per_judge"].items():
        print(
            f"    {j:8s} {m['requests']:7d} requests  point {m['point_usd']:8.2f}  worst case {m['worst_usd']:8.2f}  (max {m['max_bytes']} bytes)"
        )
    print(f"    {'total':8s} {'':16s}point {e['total_point_usd']:8.2f}  worst case {e['total_worst_usd']:8.2f}")
    budget = manifest["judge_panel"]["run"]["budget_usd"][manifest["set"]]
    print(f"  spending guide for the cap: ${budget}; the worst case only sums the ledger's per-call reservations")
    print(
        f"  requests sha256 {manifest['outputs_sha256']['requests.jsonl']}; approval template: {run_dir}/approval_template.json"
    )


def _reject_constant(name: str) -> float:
    raise ValueError(f"{name} is not allowed in an approval file")


def check_approval(
    path: Path, manifest: dict[str, JSON], cap: float, requests_sha: str, now: dt.datetime
) -> dt.datetime:
    """Check that the team's approval matches this run, its requests and the cap, and has not expired.

    Returns:
        The approval's expiry.

    Raises:
        SystemExit: Listing every problem found.
    """
    if not path.exists():
        sys.exit(f"approval refused: {path} not found")
    try:
        a = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except ValueError as e:
        sys.exit(f"approval refused: {path} is not valid JSON ({e})")
    problems = []
    if a.get("set") != manifest["set"] or a.get("run_id") != manifest["run_id"]:
        problems.append("set or run_id differs")
    if a.get("requests_sha256") != requests_sha:
        problems.append("requests_sha256 differs")
    try:
        approved_cap = float(a.get("cap_usd"))
    except (TypeError, ValueError):
        approved_cap = None
    if approved_cap is None or not math.isfinite(approved_cap) or approved_cap <= 0:
        approved_cap = None
        problems.append("cap_usd missing or not a finite number above 0")
    if approved_cap is not None and not cap <= approved_cap:
        problems.append("--cap is above the approved cap")
    if not str(a.get("approved_by") or "").strip():
        problems.append("approved_by missing")
    max_hours = float(build.config()["run"]["approval_max_hours"])
    exp = None
    try:
        exp = dt.datetime.fromisoformat(a["expires_utc"])
    except (KeyError, TypeError, ValueError):
        problems.append("expires_utc missing or unreadable")
    else:
        if exp.tzinfo is None or exp <= now or exp - now > dt.timedelta(hours=max_hours):
            problems.append(f"approval expired, not UTC, or more than {max_hours:g} h ahead")
    if problems:
        sys.exit("approval refused: " + "; ".join(problems))
    return exp


def check_run(
    run_dir: Path, cap: float, approval: Path, now: dt.datetime, git: pipeline.GitState | None = None
) -> tuple[dict[str, JSON], dt.datetime]:
    """Make every check that must pass before ``run`` spends money.

    ``git`` is the repo's git state; it is read with ``pipeline.git_state`` when None.

    Returns:
        The manifest and the approval's expiry.

    Raises:
        SystemExit: On the first failed check.
    """
    manifest = read_manifest(run_dir)
    if not isinstance(cap, int | float) or not math.isfinite(cap) or cap <= 0:
        sys.exit("--cap must be a finite number above 0")
    requests_sha = file_sha256(run_dir / "requests.jsonl")
    if requests_sha != manifest["outputs_sha256"]["requests.jsonl"]:
        sys.exit("requests.jsonl changed since the build")
    if constants.constants_sha256() != manifest["constants_sha256"]:
        sys.exit("audit_dpo/constants.yaml changed since the build: rebuild under a new run id")
    if config_sha256() != manifest.get("config_sha256"):
        sys.exit("experiment_01_judge_panel/config.yaml changed since the build: rebuild under a new run id")
    if prompt_hashes(prompts.load_panel_prompts()) != manifest["prompts_sha256"]:
        sys.exit("a prompt file changed since the build")
    changed = [p for p, h in code_hashes(SEND_CODE).items() if manifest["code_sha256"].get(p) != h]
    if changed:
        sys.exit(
            f"code that builds requests changed since the build ({', '.join(changed)}): rebuild under a new run id"
        )
    built = manifest["git"]
    if built.get("dirty") is not False or built.get("code_uncommitted") != []:
        sys.exit("this run was built from uncommitted code: commit, then build again under a new run id")
    git = pipeline.git_state(CODE_FILES) if git is None else git
    if git.get("dirty") is not False or git.get("code_uncommitted") != []:
        listed = ", ".join(git.get("code_uncommitted") or [])
        sys.exit(
            f"tracked files differ from the commit, a code file is not committed ({listed}), or git is unavailable: commit first"
        )
    expires = check_approval(approval, manifest, cap, requests_sha, now)
    if manifest["set"] == "wording":
        source = run_dir.parent / manifest["source_run_id"]
        if raw_sha256(source) != manifest["source_raw_sha256"]:
            sys.exit(
                "the census raw log changed since the wording build (a resumed census?): rebuild the wording check"
            )
        hours = float(manifest["judge_panel"]["wording_check"]["min_hours_after_census"])
        last = dt.datetime.fromisoformat(manifest["census_last_call_utc"])
        if now - last < dt.timedelta(hours=hours):
            sys.exit(f"the wording check starts at least {hours:g} h after the census's last call")
    return manifest, expires


def iter_requests(
    run_dir: Path,
    texts: build.Texts,
    done: set[str],
    skipped: list[int],
) -> Iterator[dict[str, JSON]]:
    """Yield the requests not yet done with their rebuilt, hash-checked bodies, counting skips in ``skipped[0]``."""
    panel_prompts = prompts.load_panel_prompts()
    pins = openrouter.load_pins()
    for row in openrouter.iter_jsonl(run_dir / "requests.jsonl"):
        if row["request_key"] in done:
            skipped[0] += 1
            continue
        yield {**row, "body": build.request_body(row, texts, panel_prompts, pins)}


def execute_run(
    run_dir: Path,
    cap: float,
    post: openrouter.PostFn,
    secrets: tuple[str, ...],
    texts: build.Texts,
    workers: int | None = None,
    sleep: Callable[[float], None] | None = None,
    deadline_utc: dt.datetime | None = None,
) -> dict[str, JSON]:
    """Send a run's open requests under the ledger guard, holding ``paid-run.lock`` for the whole session.

    Args:
        run_dir: The run folder.
        cap: Ledger cap in USD for the whole run, earlier sessions included.
        post: Sends one body: ``OpenRouterCaller.post``, or a fake in tests.
        secrets: Values the raw log must never contain.
        texts: Pair texts, checked against ``items.csv``.
        workers: Parallel requests; default from ``config.yaml``.
        sleep: Back-off function; default ``time.sleep``.
        deadline_utc: The approval's expiry; no call is reserved after it.

    Returns:
        The session summary, also appended to ``sessions.jsonl`` and written to ``run_summary.json``.
    """
    cfg = build.config()["run"]
    build.check_texts(score.load_items(run_dir), texts)
    with paid_run_lock(run_dir.parent):
        ledger = openrouter.Ledger(
            run_dir / "ledger.jsonl", cap, kill_files=[RUNS / "KILL", run_dir / "KILL"], deadline_utc=deadline_utc
        )
        log = openrouter.RawLog(run_dir / "raw.jsonl", secrets=secrets)
        done = openrouter.done_keys(log.path)
        skipped = [0]
        started = openrouter.utc_now()
        kwargs = {} if sleep is None else {"sleep": sleep}
        res = openrouter.dispatch(
            iter_requests(run_dir, texts, done, skipped),
            openrouter.load_pins(),
            post,
            ledger,
            log,
            workers=workers or int(cfg["workers"]),
            max_attempts=int(cfg["max_attempts"]),
            done=done,
            **kwargs,
        )
        summary = {
            "run_id": run_dir.name,
            "started_utc": started,
            "ended_utc": openrouter.utc_now(),
            "cap_usd": cap,
            "deadline_utc": None if deadline_utc is None else deadline_utc.isoformat(),
        }
        summary.update(res.__dict__)
        summary["skipped_done"] = skipped[0] + res.skipped_done
        with open(run_dir / "sessions.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(summary, sort_keys=True) + "\n")
        write_json(run_dir / "run_summary.json", summary)
    return summary


def score_census_run(
    run_dir: Path, accept_api_errors: bool = False, unblinded: bool = True, out: Path | None = None
) -> dict[str, JSON]:
    """Score a census run into ``out`` (default ``score/``) and return the summary.

    Until the census is complete the flip list is written as ``flips_INCOMPLETE.csv``, never as ``flips.csv``.
    ``unblinded`` only records whether ``--unblind`` was passed.
    """
    m = read_manifest(run_dir)
    cfg = m["judge_panel"]
    items = score.load_items(run_dir)
    verdicts, info = score.load_verdicts(run_dir)
    complete = score.blocking_open(info, accept_api_errors) == 0
    parts = [build.DROPPED, cfg["comparison_slice"]]
    res = score.score_census(items, verdicts, m["judges"], parts, cfg["flip_ties"], cfg["splits"]["gap_bins"])
    out = run_dir / "score" if out is None else out
    for stale in ("flips.csv", "flips_INCOMPLETE.csv"):
        (out / stale).unlink(missing_ok=True)
    flip_name = "flips.csv" if complete else "flips_INCOMPLETE.csv"
    files = {
        "pairs.csv": write_csv(out / "pairs.csv", res["pairs"]),
        "splits.csv": write_csv(out / "splits.csv", res["splits"]),
        flip_name: write_csv(out / flip_name, score.flips(res["pairs"])),
        "reversed_ties.csv": write_csv(out / "reversed_ties.csv", score.reversed_ties(res["pairs"])),
    }
    summary = {
        "run_id": m["run_id"],
        "set": "census",
        "scored_utc": utc_now().isoformat(timespec="seconds"),
        "complete": complete,
        "accept_api_errors": bool(accept_api_errors),
        "unblinded": bool(unblinded),
        "log": info,
        "inputs_sha256": {"requests.jsonl": file_sha256(run_dir / "requests.jsonl"), "raw.jsonl": raw_sha256(run_dir)},
        "code_sha256": code_hashes(CODE_FILES),
        **res["summary"],
        "outputs_sha256": files,
    }
    write_json(out / "summary.json", summary)
    return summary


def score_wording_run(run_dir: Path, out: Path | None = None) -> dict[str, JSON]:
    """Score how often each census class survives each wording and a rerun, and return the summary.

    Raises:
        SystemExit: If the census's requests or raw log changed since the wording build.
    """
    m = read_manifest(run_dir)
    cfg = m["judge_panel"]["wording_check"]
    source = run_dir.parent / m["source_run_id"]
    if file_sha256(source / "requests.jsonl") != m["source_requests_sha256"]:
        sys.exit("the census run's requests changed since the wording build")
    if raw_sha256(source) != m["source_raw_sha256"]:
        sys.exit("the census raw log changed since the wording build: its classes may differ from the drawn ones")
    census_verdicts, _ = score.load_verdicts(source)
    items = score.load_items(run_dir)
    verdicts, info = score.load_verdicts(run_dir)
    runs = {"rerun": (m["judge_panel"]["prompt"], int(cfg["rerun_replicate"]))}
    runs |= {p: (p, 1) for p in cfg["prompts"]}
    table = score.wording_table(items, verdicts, census_verdicts, m["judges"], runs)
    summary = {
        "run_id": m["run_id"],
        "set": "wording",
        "source_run_id": m["source_run_id"],
        "scored_utc": utc_now().isoformat(timespec="seconds"),
        "complete": info["open"] == 0,
        "log": info,
        "note": "report only: the wording check never changes a flip",
        **table,
    }
    out = run_dir / "score" if out is None else out
    write_json(out / "wording.json", summary)
    return summary


def check_score(run_dir: Path, accept_api_errors: bool = False) -> list[str]:
    """Recompute a run's score in a temporary folder and list how it differs from the saved ``score/``."""
    saved = run_dir / "score"
    if not saved.exists():
        return [f"{saved} not found: run `score` first"]
    m = read_manifest(run_dir)
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        new = Path(tmp)
        if m["set"] == "census":
            old = json.loads((saved / "summary.json").read_text(encoding="utf-8"))
            score_census_run(
                run_dir, old.get("accept_api_errors", accept_api_errors), old.get("unblinded", True), out=new
            )
            names = ["summary.json", *sorted(p.name for p in new.glob("*.csv"))]
        else:
            score_wording_run(run_dir, out=new)
            names = ["wording.json"]
        for name in sorted({*names, *(p.name for p in saved.iterdir())}):
            a, b = saved / name, new / name
            if not a.exists() or not b.exists():
                problems.append(f"{name}: present in only one of the saved and recomputed scores")
            elif name.endswith(".json"):
                ja, jb = (json.loads(p.read_text(encoding="utf-8")) for p in (a, b))
                for k in VOLATILE:
                    ja.pop(k, None)
                    jb.pop(k, None)
                if ja != jb:
                    keys = sorted(k for k in {*ja, *jb} if ja.get(k) != jb.get(k))
                    problems.append(f"{name}: differs in {keys}")
            elif a.read_bytes() != b.read_bytes():
                problems.append(f"{name}: differs")
    return problems


def pct(w: dict[str, JSON] | None) -> str:
    """Format a Wilson interval as 'p% [lo, hi] (k/n)', or 'n/a'."""
    if not w or w.get("p") is None:
        return "n/a"
    return f"{100 * w['p']:.1f}% [{100 * w['lo']:.1f}, {100 * w['hi']:.1f}] ({w['k']}/{w['n']})"


def num(x: dict[str, JSON] | float | None) -> str:
    """Format a statistic's value to three decimals, or 'n/a'."""
    v = x.get("value") if isinstance(x, dict) else x
    return "n/a" if v is None else f"{v:.3f}"


def with_ci(stat: dict[str, JSON], boot: dict[str, JSON] | None) -> str:
    """Format a statistic with its bootstrap interval."""
    if not boot or boot.get("lo") is None:
        return num(stat)
    return f"{num(stat)} [{boot['lo']:.3f}, {boot['hi']:.3f}]"


def print_census_score(s: dict[str, JSON], run_dir: Path) -> None:
    """Print a short summary of a census score."""
    log = s["log"]
    print(
        f"census {s['run_id']}: {log['final_records']}/{log['requests']} requests have a final record; "
        f"open {log['open']} {log['open_by_code']}"
    )
    if not s["complete"]:
        print("  WARNING: the census is not complete; the flip list is flips_INCOMPLETE.csv and is not final")
    q1 = s["q1"]
    for part, p in q1["parts"].items():
        n = p["pairs"]
        print(f"  {part}: class shares of all pairs (n={n['all']}) | non-tie (n={n['nontie']}) | ties (n={n['ties']})")
        for cls in q1["classes"]:
            print(f"    {cls:20s} {pct(p['all'][cls]):32s} | {pct(p['nontie'][cls]):32s} | {pct(p['ties'][cls])}")
        b = p["all"]["reversed_bounds"]
        if b["missing_could_be_reversed"]:
            print(f"    Reversed if every possibly-Reversed Missing pair were Reversed: {100 * b['upper']:.1f}%")
    d = q1.get("reversal_difference")
    if d:
        for sub in ("all", "nontie"):
            x = d[sub]
            if x["diff"] is not None:
                print(f"  {d['what']} ({sub}): {100 * x['diff']:.1f} points [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]")
    a = s["judge_agreement"]["all"]
    t = a["three_judges"]
    print(
        f"  across the three judges (pair x order units): Fleiss kappa {num(t['fleiss_kappa'])}, Krippendorff alpha {num(t['krippendorff_alpha'])}, Gwet AC1 {num(t['gwet_ac1'])}"
    )
    for j, v in a["per_judge"].items():
        print(f"  {j:8s} order consistency {pct(v['order_consistency'])}; A both orders {pct(v['same_letter_A'])}")
    for part, lb in s["length_baseline"].items():
        print(
            f"  {part} length: Reversed with UF-rejected longer {pct(lb['reversed_rejected_longer'])} vs base {pct(lb['base_rejected_longer'])}"
        )
    rule = s["flip_rule"]
    print(
        f"  Audit DPO flips ({rule['rule']}): {s['flips']}, of which ties {s['flips_that_are_ties']}; "
        f"H50 Reversed ties {s['reversed_ties_h50']} (reversed_ties.csv)"
    )
    print(f"  full tables: {run_dir}/score/summary.json, pairs.csv and splits.csv (report-only splits)")


def print_wording_score(s: dict[str, JSON], run_dir: Path) -> None:
    """Print a short summary of a wording score."""
    print(
        f"wording {s['run_id']} (census {s['source_run_id']}): {s['log']['final_records']}/{s['log']['requests']} requests final; report only"
    )
    for cls, b in s["classes"].items():
        if cls == "all":
            continue
        runs = "; ".join(f"{k} {pct(v['keeps_class'])}" for k, v in b["runs"].items())
        print(f"  {cls} (n={b['n']}) keeps its census class: {runs}")
        for k, v in b["vs_rerun"].items():
            if v["diff"] is None:
                continue
            t = v["table"]
            print(
                f"    {k} minus rerun: {100 * v['diff']:+.1f} points [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}], "
                f"exact McNemar p {v['mcnemar_exact_p']:.3g} (kept under {k} only {t['first_only']}, under rerun only {t['second_only']})"
            )
    ag = s["classes"]["all"]["agreement"]
    print(
        "  agreement on all pairs: "
        + "; ".join(f"{g}: alpha {num(v['krippendorff_alpha'])}, AC1 {num(v['gwet_ac1'])}" for g, v in ag.items())
    )
    print(f"  full table: {run_dir}/score/wording.json")


def make_audit(
    census_dir: Path, audit_dir: Path, audit_id: str, fr: pd.DataFrame, accept_api_errors: bool = False
) -> dict[str, JSON]:
    """Draw the audit pairs, write the blinded sheets and instructions, and keep the key and salt in ``key/``.

    Raises:
        SystemExit: If sheets already exist for this audit id or the census is not complete.
    """
    sheets_dir, key_dir = audit_dir / "sheets", audit_dir / "key"
    if sheets_dir.exists():
        sys.exit(f"{sheets_dir} exists: sheets are written once; use a new --run-id")
    cfg = build.config()["audit"]
    pairs, _, _, m = census_state(census_dir, accept_api_errors)
    salt = token_hex(16)
    key = audit.draw(pairs, cfg, m["judge_panel"]["comparison_slice"], salt, m["judges"])
    panel_prompts = prompts.load_panel_prompts()
    template = panel_prompts[m["judge_panel"]["prompt"]].text
    texts = build.texts_for(fr, key.item_key)
    files = {}
    for author in cfg["authors"]:
        path = sheets_dir / audit.sheet_name(author)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(audit.sheet_csv(key, author, texts, template), encoding="utf-8", newline="")
        files[f"sheets/{path.name}"] = file_sha256(path)
    instructions = audit.instructions_text(template, cfg["authors"])
    (audit_dir / "INSTRUCTIONS.txt").write_text(instructions, encoding="utf-8")
    files["key/audit_key.csv"] = write_csv(key_dir / "audit_key.csv", key)
    (key_dir / "salt.txt").write_text(salt + "\n", encoding="utf-8")
    files["key/salt.txt"] = file_sha256(key_dir / "salt.txt")
    manifest = {
        "manifest": "author-audit",
        "run_id": audit_id,
        "census_run_id": census_dir.name,
        "census_requests_sha256": file_sha256(census_dir / "requests.jsonl"),
        "census_raw_sha256": raw_sha256(census_dir),
        "accept_api_errors": bool(accept_api_errors),
        "created_utc": utc_now().isoformat(timespec="seconds"),
        "git": pipeline.git_state(CODE_FILES),
        "config": cfg,
        "judges": m["judges"],
        "prompt_sha256": panel_prompts[m["judge_panel"]["prompt"]].sha256,
        "code_sha256": code_hashes(CODE_FILES),
        "n_pairs": len(key),
        "outputs_sha256": files,
    }
    write_json(audit_dir / "manifest.json", manifest)
    return manifest


def score_audit_run(audit_dir: Path, labels_dir: Path, allow_blank: bool = False) -> dict[str, JSON]:
    """Score the filled sheets against each other and against the panel.

    Raises:
        SystemExit: If a sheet is missing or the census raw log changed since the draw.
    """
    m = json.loads((audit_dir / "manifest.json").read_text(encoding="utf-8"))
    census = audit_dir.parent / m["census_run_id"]
    if raw_sha256(census) != m["census_raw_sha256"]:
        sys.exit("the census raw log changed since the audit was drawn: the key's panel classes may be stale")
    authors = m["config"]["authors"]
    key = pd.read_csv(audit_dir / "key" / "audit_key.csv", dtype={"id": str})
    labels = {}
    for a in authors:
        path = labels_dir / audit.sheet_name(a)
        if not path.exists():
            sys.exit(f"{path} not found: every author's filled sheet is needed")
        labels[a] = audit.read_labels(path, key.id.tolist(), allow_blank=allow_blank)
    codes = audit.code_labels(key, labels)
    boot_seed = sampling.h_int(m["config"]["purposes"]["bootstrap"], m["run_id"]) % 2**63
    summary = {
        "run_id": m["run_id"],
        "census_run_id": m["census_run_id"],
        "scored_utc": utc_now().isoformat(timespec="seconds"),
        "allow_blank": bool(allow_blank),
        "labels_sha256": {a: file_sha256(labels_dir / audit.sheet_name(a)) for a in authors},
        "bootstrap": {"replicates": int(m["config"]["bootstrap_replicates"]), "seed": boot_seed},
        **audit.score(key, codes, authors, m["judges"], int(m["config"]["bootstrap_replicates"]), boot_seed),
    }
    out = audit_dir / "score"
    write_csv(out / "labels_coded.csv", key[["id", "item_key", "part", "panel_status", "flip"]].merge(codes, on="id"))
    write_json(out / "audit_score.json", summary)
    return summary


def print_audit_score(s: dict[str, JSON], audit_dir: Path) -> None:
    """Print a short summary of the audit score."""
    print(f"author audit {s['run_id']}: labels per author {s['labels_per_author']}")
    for g, ag in s["agreement"].items():
        b = ag["bootstrap_95"]
        print(
            f"  {g}: Fleiss kappa {with_ci(ag['fleiss_kappa'], b['fleiss_kappa'])} (n={ag['n_complete_units']}), "
            f"Krippendorff alpha {with_ci(ag['krippendorff_alpha'], b['krippendorff_alpha'])}, "
            f"Gwet AC1 {with_ci(ag['gwet_ac1'], b['gwet_ac1'])}"
        )
    for j, v in s["majority_vs_judge"].items():
        print(f"  author majority vs {j}: agreement {pct(v['agreement'])}, Cohen kappa {num(v['cohen_kappa'])}")
    ps = s["precision_set"]
    print(
        f"  precision (flip-list pairs whose author majority prefers UF-rejected): {pct(s['precision_panel_reversed'])}; "
        f"pick-the-longer on the same pairs {pct(ps['length_rule_agrees_with_majority'])}; UF-rejected longer {pct(ps['rejected_longer'])}"
    )
    for part, p in s["per_part"].items():
        print(
            f"  {part:13s} agrees with the panel {pct(p['agrees_with_panel'])}; pick-the-longer {pct(p['length_rule_agrees_with_majority'])}"
        )
    r = s["random_h50_prefers_rejected"]
    print(
        f"  random H50, author majority prefers UF-rejected: non-tie {pct(r['nontie'])}; ties included {pct(r['incl_ties'])}"
    )
    print(f"  full table: {audit_dir}/score/audit_score.json")


def build_inputs(info: dict[str, JSON]) -> dict[str, JSON]:
    """Add the checked pins of the raw UltraFeedback files to the frame's input record."""
    raw = {n: pipeline.verify_input(n) for n in constants.load()["inputs"] if n.startswith(uf_source.PIN_PREFIX)}
    return {**info, "inputs": {**info["inputs"], **raw}}


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build items, requests and manifest")
    b.add_argument("--set", choices=["census", "wording"], required=True, dest="set_name")
    b.add_argument("--run-id", required=True)
    b.add_argument("--source-run-id", help="wording: the finished census run")
    b.add_argument("--unblind", action="store_true", help="wording: " + UNBLIND_HELP)
    b.add_argument("--accept-api-errors", action="store_true", help="wording: count API_ERROR finals as missing")
    r = sub.add_parser("run", help="send the requests (PAID)")
    r.add_argument("--run-id", required=True)
    r.add_argument("--cap", type=positive_usd, required=True, help="ledger cap in USD for the whole run")
    r.add_argument("--approval", required=True, help="the team's filled approval JSON for this run")
    r.add_argument("--workers", type=int)
    r.add_argument(SPEND_FLAG, dest="spend_ok", action="store_true")
    s = sub.add_parser("score", help="score a run's raw log")
    s.add_argument("--run-id", required=True)
    s.add_argument("--unblind", action="store_true", help="census: " + UNBLIND_HELP)
    s.add_argument("--check", action="store_true", help="recompute and compare with the saved score/; write nothing")
    s.add_argument("--accept-api-errors", action="store_true", help="census: count API_ERROR finals as missing")
    a = sub.add_parser("audit-sheet", help="draw the author audit and write blinded sheets")
    a.add_argument("--census-run-id", required=True)
    a.add_argument("--run-id", required=True)
    a.add_argument("--accept-api-errors", action="store_true", help="count API_ERROR finals of the census as missing")
    c = sub.add_parser("audit-score", help="score the filled audit sheets")
    c.add_argument("--run-id", required=True)
    c.add_argument("--labels", required=True, help="folder with the filled sheet_<author>.csv files")
    c.add_argument("--allow-blank", action="store_true", help="accept blank labels as missing (recorded)")
    args = ap.parse_args(argv)

    run_dir = run_path(args.run_id)
    if args.cmd == "build":
        if args.set_name == "wording":
            check_rewordings()
            if not args.source_run_id:
                sys.exit("--set wording needs --source-run-id (the finished census run)")
            if not args.unblind:
                sys.exit("--set wording draws on the census classes, so it needs --unblind: " + UNBLIND_HELP)
        fr, info = pipeline.load_frame()
        if args.set_name == "census":
            annotations = build.uf_annotations(build.census_frame(fr.frame))
            manifest = build_census(run_dir, args.run_id, fr.frame, build_inputs(info), annotations)
        else:
            manifest = build_wording(
                run_dir, args.run_id, run_path(args.source_run_id), fr.frame, info, utc_now(), args.accept_api_errors
            )
        print_build(manifest, run_dir)
        return 0
    if args.cmd == "run":
        if not args.spend_ok:
            sys.exit(f"Refusing: `run` makes paid API calls. Pass {SPEND_FLAG} after the team's go-ahead.")
        _, expires = check_run(run_dir, args.cap, Path(args.approval), utc_now())
        fr, _ = pipeline.load_frame()
        texts = build.texts_for(fr.frame, score.load_items(run_dir).item_key)
        caller = openrouter.OpenRouterCaller(spend_ok=True, timeout_s=float(build.config()["run"]["timeout_s"]))
        summary = execute_run(
            run_dir, args.cap, caller.post, caller.secrets, texts, workers=args.workers, deadline_utc=expires
        )
        print(json.dumps(summary, indent=1))
        return 1 if summary["halted"] else 0
    if args.cmd == "score":
        m = read_manifest(run_dir)
        if m["set"] == "census" and not args.unblind:
            sys.exit("`score` of a census shows its results, so it needs --unblind: " + UNBLIND_HELP)
        if args.check:
            problems = check_score(run_dir, args.accept_api_errors)
            for p in problems:
                print(f"  DIFFERS {p}")
            print(f"score --check {args.run_id}: {'OK' if not problems else f'{len(problems)} differences'}")
            return 1 if problems else 0
        if m["set"] == "census":
            summary = score_census_run(run_dir, args.accept_api_errors, unblinded=True)
            print_census_score(summary, run_dir)
            return 0 if summary["complete"] else 1
        print_wording_score(score_wording_run(run_dir), run_dir)
        return 0
    if args.cmd == "audit-sheet":
        fr, _ = pipeline.load_frame()
        manifest = make_audit(run_path(args.census_run_id), run_dir, args.run_id, fr.frame, args.accept_api_errors)
        print(
            f"author audit {args.run_id}: {manifest['n_pairs']} pairs; sheets in {run_dir}/sheets/, read {run_dir}/INSTRUCTIONS.txt"
        )
        print(f"  the key is in {run_dir}/key/: do not open it before all sheets are labelled")
        return 0
    if args.cmd == "audit-score":
        print_audit_score(score_audit_run(run_dir, Path(args.labels), args.allow_blank), run_dir)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
