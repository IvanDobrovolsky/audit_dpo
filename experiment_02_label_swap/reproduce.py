"""Recompute Experiment 2's results from the pinned replies, judge calls and per-pair losses, and compare."""

import logging
import sys

import pandas as pd

import audit_dpo.config
import audit_dpo.log
from experiment_02_label_swap import config
from experiment_02_label_swap.analysis import agreement, comparison, training_sets
from experiment_02_label_swap.eval import jobs, score

logger = logging.getLogger(__name__)

MARK = {True: "[same]", False: "[differs]", None: "[missing]"}


def outputs() -> dict[str, str]:
    """Return each results file recomputed in memory from the pinned outputs revision."""
    folder = audit_dpo.config.REVISIONS["label_swap"].folder
    config.RUNS_DIR, config.EVAL = folder, folder / "eval"  # read the published tree, not runs/exp2
    gamed = pd.read_csv(audit_dpo.config.INPUTS["alpaca_eval_gamed"].path)
    tables, results = score.score_all(jobs.pulled(), gamed)
    return {
        "benchmarks.csv": score.results_text(results),
        "benchmark_differences.csv": comparison.differences_text(tables, gamed),
        "selective_dpo_agreement.json": agreement.report_text(),
        "training_sets.csv": training_sets.table_text(),
    }


def main() -> int:
    """Log [same], [differs] or [missing] for each results file; return 0 only if all match."""
    checks: dict[str, bool | None] = {}
    for name, text in outputs().items():
        path = config.RESULTS / name
        checks[name] = path.read_bytes() == text.encode("utf-8") if path.exists() else None
    for name, same in checks.items():
        logger.info("%s experiment_02_label_swap/results/%s", MARK[same], name)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    audit_dpo.log.setup()
    sys.exit(main())
