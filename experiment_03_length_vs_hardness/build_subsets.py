"""Build the training subsets for the length arms: Easy-50, Rand-50, Len-50 and Easy-Len-50 (no training, no API calls).

The rules are in ``audit_dpo/subsets.py``; the settings are in ``audit_dpo/constants.yaml`` under ``length_subsets``.

Usage (from the repo root):
    nice .venv/bin/python -B experiment_03_length_vs_hardness/build_subsets.py           # build
    nice .venv/bin/python -B experiment_03_length_vs_hardness/build_subsets.py --check   # rebuild, compare, write nothing

Writes:
- ``runs/<run_id>/length_subsets.csv``: every frame pair with a 0/1 column per arm, sorted by prompt_id (git-ignored);
- ``runs/<run_id>/manifest.json``: git commit, settings, input and code hashes, hardware, times, cost;
- ``experiment_03_length_vs_hardness/results/length_subsets.json``: a small summary (sizes, per-arm hashes and balance
  numbers) that ``--check`` recomputes and compares.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from audit_dpo import constants, frame, pipeline, subsets, uf_source
from audit_dpo.hashspec import file_sha256

HERE = Path(__file__).resolve().parent
ROOT = constants.REPO_ROOT
SUMMARY = HERE / "results" / "length_subsets.json"
CODE_FILES = [
    "audit_dpo/subsets.py",
    "audit_dpo/frame.py",
    "audit_dpo/sampling.py",
    "audit_dpo/uf_source.py",
    "audit_dpo/hashspec.py",
    "audit_dpo/constants.py",
    "audit_dpo/constants.yaml",
    "experiment_03_length_vs_hardness/build_subsets.py",
    "pyproject.toml",
    "uv.lock",
]


def verify_inputs() -> dict[str, Any]:
    """Check every input against its pinned SHA-256: UF-binarized, the selector and the six raw UltraFeedback files."""
    names = ["uf_binarized", *sorted(n for n in constants.load()["inputs"] if n.startswith(uf_source.PIN_PREFIX))]
    return {"inputs": {n: pipeline._verify_input(n) for n in names}, "selector": pipeline.resolve_selector()}


def build_all(pins: dict[str, Any]) -> tuple[pd.DataFrame, str, dict[str, Any]]:
    """Build the table, check it, and return (table, CSV text, summary)."""
    c = constants.load()
    cfg = subsets.config()
    fr = frame.build_frame(
        frame.load_uf(constants.repo_path(c["inputs"]["uf_binarized"]["local"])),
        frame.load_selector(constants.repo_path(pins["selector"]["path"])),
    ).frame
    regime = uf_source.regime(uf_source.sources(fr.instruction))  # stops if a prompt has no raw UF source
    table = subsets.build(fr, regime, cfg)
    checks = subsets.check(table, cfg, n_frame=c["frame"]["n_frame"], h50=c["frame"]["h50"])
    csv_text = table.to_csv(index=False, lineterminator="\n")
    summary = {
        "what": "Training subsets for the length arms (docs/plan.md §3.5); rules in audit_dpo/subsets.py",
        "settings": {**cfg, "effective_purposes": {a: subsets.purpose(a, cfg) for a in cfg["purposes"]}},
        "inputs_sha256": {n: v["sha256"] for n, v in pins["inputs"].items()} | {"selector": pins["selector"]["sha256"]},
        "checks_passed": checks,
        "arms": subsets.balance(table),
        "csv_rows": len(table),
        "csv_columns": list(table.columns),
        "csv_sha256": hashlib.sha256(csv_text.encode("utf-8")).hexdigest(),
    }
    return table, csv_text, json.loads(json.dumps(summary))  # plain JSON types, as read back by --check


def _diff(a: Any, b: Any, path: str = "") -> list[str]:
    """Paths where two JSON values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in _diff(a.get(k), b.get(k), f"{path}.{k}")]
    return [] if a == b else [f"{path or '.'}: {b!r} -> {a!r}"]


def _git() -> dict[str, Any]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit.stdout.strip(), "dirty": bool(status.stdout.strip())}


def main() -> None:
    """Build the subsets, or with ``--check`` rebuild them and compare with the saved summary."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", default="length-subsets-v1", help="output folder under runs/")
    ap.add_argument("--check", action="store_true", help="rebuild in memory and compare with results/; write nothing")
    args = ap.parse_args()

    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    git = _git()
    pins = verify_inputs()
    _, csv_text, summary = build_all(pins)

    rel = SUMMARY.relative_to(ROOT).as_posix()
    if args.check:
        if not SUMMARY.exists():
            sys.exit(f"--check: {rel} does not exist; build first")
        diffs = _diff(summary, json.loads(SUMMARY.read_text(encoding="utf-8")))
        if diffs:
            print(f"length subsets: {len(diffs)} difference(s) from {rel}:")
            print("\n".join(f"  {d}" for d in diffs[:50]))
            sys.exit(1)
        print(f"length subsets: rebuilt and identical to {rel} (csv {summary['csv_sha256'][:12]})")
        return

    run_dir = ROOT / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "length_subsets.csv").write_bytes(csv_text.encode("utf-8"))
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_bytes((json.dumps(summary, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    manifest = {
        "manifest": "length-subsets",
        "run_id": args.run_id,
        "started_utc": started,
        "finished_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "cost_usd": 0,
        "git": git,
        "settings": summary["settings"],
        "inputs": pins,
        "constants_sha256": constants.constants_sha256(),
        "code_sha256": {p: file_sha256(constants.repo_path(p)) for p in CODE_FILES},
        "hardware": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "os": platform.platform(),
        },
        "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
        "outputs_sha256": {"length_subsets.csv": summary["csv_sha256"], rel: file_sha256(SUMMARY)},
    }
    (run_dir / "manifest.json").write_bytes((json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    sizes = {a: v["n"] for a, v in summary["arms"].items()}
    print(f"length subsets: {sizes}; wrote runs/{args.run_id}/ and {rel}")


if __name__ == "__main__":
    main()
