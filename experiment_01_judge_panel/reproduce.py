"""Recompute Experiment 1's results from runs/ and compare them with results/; it never sends a request.

Run: nice .venv/bin/python -B -m experiment_01_judge_panel.reproduce
"""

from __future__ import annotations

import sys

from audit_dpo import results
from experiment_01_judge_panel import config, score, wording


def main() -> int:
    """Return 0 if every recomputed file matches its copy in results/ or there are no panel results yet, else 1."""
    if not (config.RESULTS / "q1.json").exists():
        print("experiment 1: no panel results yet")
        return 0
    try:
        files = score.compute()[1]
        if (config.RESULTS / wording.RESULT).exists():
            files |= wording.compute()
    except ValueError as e:
        print(f"experiment 1: {e}")
        return 1
    return 0 if results.compare(files) else 1


if __name__ == "__main__":
    sys.exit(main())
