"""Preparation (S0) dry run for the judge-panel calibration ($0, offline, CPU only).

Pipeline steps 02 frame -> 03 sample -> 04 render (protocol v1.2 §8); writes into runs/<run_id>/ (git-ignored).

Usage (from the repo root; run tests first so the junit file is hashed into the manifest), or ``make dryrun``:
    nice .venv/bin/python -m pytest -q --junitxml=runs/<run_id>/pytest_stage2.xml
    nice .venv/bin/python experiment_01_judge_panel/prepare_dryrun.py --run-id <run_id>
"""

from __future__ import annotations

import argparse
import json
import time

from dpoaudit import constants, pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    run_dir = constants.repo_path(f"runs/{args.run_id}")
    t0 = time.time()
    m = pipeline.run(args.run_id, run_dir)
    print(
        json.dumps(
            {"run_dir": str(run_dir), "seconds": round(time.time() - t0, 1), "outputs_sha256": m["outputs_sha256"]},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
