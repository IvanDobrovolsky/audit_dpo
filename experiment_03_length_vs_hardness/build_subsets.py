"""Build the training-subset table, stop unless it is the published one, and write its summary to results/."""

import json
import logging
import sys

import audit_dpo.config
import audit_dpo.log
from audit_dpo import ultrafeedback
from experiment_03_length_vs_hardness import config, subsets

logger = logging.getLogger(__name__)

SUMMARY = config.RESULTS / "length_subsets.json"


def build() -> tuple[str, str]:
    """Return the training table as CSV text and its summary as JSON text."""
    pairs = ultrafeedback.load_ranked_pairs()
    pairs["regime"] = ultrafeedback.regime(ultrafeedback.sources(pairs.instruction))
    table = subsets.table(pairs)
    random_subsets = ["rand50", "len50"]
    summary = {
        "what": "Training subsets for the length runs; rules in experiment_03_length_vs_hardness/subsets.py",
        "settings": {
            "version": 1,
            "seed": audit_dpo.config.SEED,
            "size": int(table.in_easy50.sum()),
            "n_groups": config.N_GROUPS,
            "len50_cells": config.LEN50_CELLS,
            "draw": config.DRAW,
            "purposes": {subset: subset for subset in random_subsets},
            "effective_purposes": {subset: subsets.purpose(subset) for subset in random_subsets},
        },
        "checks_passed": subsets.layout(table),
        "arms": subsets.balance(table),
        "csv_rows": len(table),
        "csv_columns": list(table.columns),
    }
    return table.to_csv(index=False, lineterminator="\n"), json.dumps(summary, indent=1, ensure_ascii=False) + "\n"


def main() -> None:
    """Build the table and its summary, compare the table with the published one, and write the summary."""
    table, summary = build()
    if audit_dpo.config.INPUTS["length_subsets"].path.read_bytes() != table.encode("utf-8"):
        sys.exit("build_subsets: the built table differs from the published one; publish it with publish_subsets")
    SUMMARY.write_bytes(summary.encode("utf-8"))
    logger.info(
        "the built table is the published one; wrote %s", SUMMARY.relative_to(audit_dpo.config.REPO_ROOT).as_posix()
    )


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
