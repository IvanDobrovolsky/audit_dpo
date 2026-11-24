"""Recompute Experiment 3's results and the training table; compare them with results/ and the published table.

Run: nice .venv/bin/python -B -m experiment_03_length_vs_hardness.reproduce
"""

from __future__ import annotations

import sys

from audit_dpo import config, results
from experiment_03_length_vs_hardness import build_subsets, length_vs_hardness


def main() -> int:
    """Return 0 if every recomputed file matches its copy on disk, else 1."""
    table, summary = build_subsets.build_all()
    files = length_vs_hardness.compute() | summary
    if build_subsets.PUBLISHED in config.INPUTS:
        files[config.input_path(build_subsets.PUBLISHED)] = table
    return 0 if results.compare(files) else 1


if __name__ == "__main__":
    sys.exit(main())
