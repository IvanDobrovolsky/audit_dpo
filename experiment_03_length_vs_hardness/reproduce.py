"""Recompute Experiment 3's results and training table, and compare them byte for byte with results/ and data/."""

import logging
import sys
from pathlib import Path

import audit_dpo.config
import audit_dpo.log
from experiment_03_length_vs_hardness import build_subsets, length_vs_hardness

logger = logging.getLogger(__name__)


def compare(path: Path, text: str) -> bool:
    """Print [same] or [differs] for a file, and return whether it holds exactly ``text``."""
    same = path.read_bytes() == text.encode("utf-8")
    logger.info("[%s] %s", "same" if same else "differs", path.relative_to(audit_dpo.config.REPO_ROOT).as_posix())
    return same


def main() -> None:
    """Compare the report, the summary and the training table with the files on disk; exit 1 unless all are the same."""
    table, summary = build_subsets.build()
    same = [
        compare(length_vs_hardness.OUT, length_vs_hardness.report()),
        compare(build_subsets.SUMMARY, summary),
        compare(audit_dpo.config.INPUTS["length_subsets"].path, table),
    ]
    sys.exit(0 if all(same) else 1)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
