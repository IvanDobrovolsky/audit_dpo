"""Checks before a paid run sends anything: its build and the team's approval file in force."""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import NoReturn

import build_requests
import config
import openrouter
from audit_dpo.hashspec import JSON, file_sha256

APPROVAL_NAME = re.compile(r"\d\d\.json")  # two digits, so 1.json and 01.json cannot both be in force


def refuse(message: str) -> NoReturn:
    """Exit with a one-line refusal."""
    raise SystemExit(f"refused: {message}")


def check_build(run_dir: Path) -> dict[str, JSON]:
    """Return the run's manifest after checking its requests file and that it was built from committed code."""
    path = run_dir / "manifest.json"
    if not path.exists():
        refuse(f"{path} not found: build the run first")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if file_sha256(run_dir / "requests.jsonl") != manifest["requests_sha256"]:
        refuse("requests.jsonl changed since the build")
    # Code may change between sessions: each body is rebuilt and checked against its body_sha256 before it is sent.
    if manifest["git"]["dirty"] is not False or manifest["git"]["code_uncommitted"] != []:
        refuse("the run was built from uncommitted code: commit, then rebuild under a new run id")
    return manifest


def newest_approval(run_dir: Path) -> Path:
    """Return the approval file in force: the highest-numbered approvals/NN.json."""
    folder = run_dir / "approvals"
    files = sorted(folder.glob("*.json")) if folder.is_dir() else []
    misnamed = [p.name for p in files if not APPROVAL_NAME.fullmatch(p.name)]
    if misnamed:
        refuse(f"approvals/{misnamed[0]}: approval files are named 01.json, 02.json and so on")
    if not files:
        refuse(f"no approval file in {folder}: the team copies approval_template.json to approvals/01.json")
    return max(files, key=lambda p: int(p.stem))


def parse_utc_time(text: JSON) -> dt.datetime | None:
    """Return an ISO 8601 time with a UTC offset, or None."""
    with contextlib.suppress(TypeError, ValueError):
        t = dt.datetime.fromisoformat(text)
        return t if t.tzinfo is not None else None
    return None


def approval_problems(a: Mapping[str, JSON], manifest: Mapping[str, JSON], now: dt.datetime) -> list[str]:
    """Return what is wrong with an approval: its run, requests, signer, cap or times."""
    cap, limit, hours = a.get("cap_usd"), build_requests.CAP_LIMIT_USD[manifest["kind"]], config.APPROVAL_MAX_HOURS
    cap_ok = (openrouter.nonnegative_number(cap) or 0) > 0
    approved, expires = parse_utc_time(a.get("approved_utc")), parse_utc_time(a.get("expires_utc"))
    times_ok = approved is not None and expires is not None
    too_long = times_ok and expires - approved > dt.timedelta(hours=hours)
    checks = {
        "run_id differs from the run": a.get("run_id") != manifest["run_id"],
        "requests_sha256 differs": a.get("requests_sha256") != manifest["requests_sha256"],
        "approved_by is empty": not str(a.get("approved_by") or "").strip(),
        "cap_usd must be a finite number above 0": not cap_ok,
        f"cap_usd is above the limit of {limit:g}": cap_ok and cap > limit,
        "approved_utc and expires_utc must be ISO 8601 times with a UTC offset": not times_ok,
        "approved_utc is in the future": times_ok and approved > now,
        "the approval has expired": times_ok and now >= expires,
        f"expires_utc is more than {hours} h after approved_utc": too_long,
    }
    return [problem for problem, failed in checks.items() if failed]


def load_approval(run_dir: Path, manifest: Mapping[str, JSON], now: dt.datetime) -> dict[str, JSON]:
    """Return the approval in force after checking it against the run, its requests, the cap limit and the clock."""
    path = newest_approval(run_dir)
    name = f"approvals/{path.name}"
    try:
        a = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda c: refuse(f"{name} holds {c}"))
    except ValueError as e:
        refuse(f"{name} is not valid JSON ({e})")
    problems = approval_problems(a, manifest, now) if isinstance(a, dict) else ["not a JSON object"]
    if problems:
        refuse(f"{name}: " + "; ".join(problems))
    keep = {"cap_usd": float(a["cap_usd"]), "approved_by": a["approved_by"], "expires_utc": a["expires_utc"]}
    return {"file": name, "sha256": file_sha256(path), **keep}
