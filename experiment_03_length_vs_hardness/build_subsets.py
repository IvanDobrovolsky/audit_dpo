"""Build the four training subsets of the length runs: Easy-50, Rand-50, Len-50 and Easy-Len-50.

Run: nice .venv/bin/python -B experiment_03_length_vs_hardness/build_subsets.py
It writes results/length_subsets.json, and the table with a manifest of the current tree to runs/<RUN_ID>/.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import TypedDict

import subsets
from audit_dpo import constants, provenance, ultrafeedback
from audit_dpo.hashing import JSON, file_sha256

HERE = Path(__file__).resolve().parent
ROOT = constants.REPO_ROOT
SUMMARY = HERE / "results" / "length_subsets.json"
RUN_ID = "length-subsets-v1"
CODE_FILES = [
    "experiment_03_length_vs_hardness/subsets.py",
    "experiment_03_length_vs_hardness/config.py",
    "audit_dpo/ultrafeedback.py",
    "audit_dpo/sampling.py",
    "audit_dpo/hashing.py",
    "audit_dpo/provenance.py",
    "audit_dpo/constants.py",
    "experiment_03_length_vs_hardness/build_subsets.py",
    "pyproject.toml",
    "uv.lock",
]


class Pins(TypedDict):
    """Each checked input's pin record, and the selector's."""

    inputs: dict[str, dict[str, str | bool | None]]
    selector: dict[str, str | bool]


def build_all() -> tuple[str, dict[str, JSON], Pins]:
    """Build the table from inputs checked against their pinned SHA-256, check it, and return (CSV, summary, pins).

    The checked inputs are UF-binarized, the selector and the six raw UltraFeedback files.
    """
    cfg = subsets.settings()
    pairs, ranked_checks = ultrafeedback.load_ranked_pairs()
    raw = sorted(n for n in constants.INPUTS if n.startswith(ultrafeedback.RAW_PREFIX))
    raw_pins = {n: ultrafeedback.verify_input(n) for n in raw}
    pins: Pins = {"inputs": ranked_checks["inputs"] | raw_pins, "selector": ranked_checks["selector"]}
    regime = ultrafeedback.regime(ultrafeedback.sources(pairs.instruction))  # stops if a prompt has no raw UF source
    table = subsets.build(pairs, regime, cfg)
    checks = subsets.check(table, cfg, n_pairs=constants.PAIR_COUNTS["n_pairs"], h50=constants.PAIR_COUNTS["h50"])
    csv_text = table.to_csv(index=False, lineterminator="\n")
    summary = {
        "what": "Training subsets for the length runs; rules in experiment_03_length_vs_hardness/subsets.py",
        "settings": {**cfg, "effective_purposes": {a: subsets.purpose(a, cfg) for a in cfg["purposes"]}},
        "inputs_sha256": {n: v["sha256"] for n, v in pins["inputs"].items()} | {"selector": pins["selector"]["sha256"]},
        "checks_passed": checks,
        "arms": subsets.balance(table),
        "csv_rows": len(table),
        "csv_columns": list(table.columns),
        "csv_sha256": hashlib.sha256(csv_text.encode("utf-8")).hexdigest(),
    }
    return csv_text, json.loads(json.dumps(summary)), pins  # plain JSON types, as read back from the file


def write_run(
    run_dir: Path, csv_text: str, summary: dict[str, JSON], pins: Pins, git: provenance.GitState, started: str
) -> None:
    """Write the table and this run's manifest (git state, pins, hashes, environment) to the run folder."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "length_subsets.csv").write_bytes(csv_text.encode("utf-8"))
    manifest = {
        "manifest": "length-subsets",
        "run_id": run_dir.name,
        "started_utc": started,
        "finished_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "cost_usd": 0,
        "git": git,
        "settings": summary["settings"],
        "inputs": pins,
        "code_sha256": {p: file_sha256(constants.repo_path(p)) for p in CODE_FILES},
        "environment": provenance.environment(),
        "outputs_sha256": {
            "length_subsets.csv": summary["csv_sha256"],
            SUMMARY.relative_to(ROOT).as_posix(): file_sha256(SUMMARY),
        },
    }
    (run_dir / "manifest.json").write_bytes((json.dumps(manifest, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))


def main() -> None:
    """Write the summary to results/ and the run to runs/<RUN_ID>/; refuse if that folder holds another table."""
    started = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    git = provenance.git_state(CODE_FILES)
    csv_text, summary, pins = build_all()
    run_dir, table = ROOT / "runs" / RUN_ID, ROOT / "runs" / RUN_ID / "length_subsets.csv"
    if run_dir.exists() and not (table.is_file() and file_sha256(table) == summary["csv_sha256"]):
        sys.exit(f"runs/{RUN_ID} exists with another table: a run folder is never overwritten; set a new RUN_ID")
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_bytes((json.dumps(summary, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    write_run(run_dir, csv_text, summary, pins, git, started)
    sizes = {a: v["n"] for a, v in summary["arms"].items()}
    print(f"length subsets: {sizes}; wrote {SUMMARY.relative_to(ROOT).as_posix()} and runs/{RUN_ID}/")


if __name__ == "__main__":
    main()
