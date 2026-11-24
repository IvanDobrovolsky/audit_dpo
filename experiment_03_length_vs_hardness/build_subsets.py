"""Build the four training subsets of the length runs: Easy-50, Rand-50, Len-50 and Easy-Len-50."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import audit_dpo.config
from audit_dpo import results, ultrafeedback
from experiment_03_length_vs_hardness import config, subsets

SUMMARY = config.RESULTS / "length_subsets.json"
PUBLISHED = "length_subsets"  # the published table's name in audit_dpo.config.INPUTS


def build_all() -> tuple[str, dict[Path, str]]:
    """Build the table from UF-binarized, the selector and the raw UF files; return its CSV and its summary file."""
    cfg = subsets.settings()
    pairs = ultrafeedback.load_ranked_pairs()
    regime = ultrafeedback.regime(ultrafeedback.sources(pairs.instruction))  # stops if a prompt has no raw UF source
    table = subsets.build(pairs, regime, cfg)
    checks = subsets.check(
        table, cfg, n_pairs=audit_dpo.config.PAIR_COUNTS["n_pairs"], h50=audit_dpo.config.PAIR_COUNTS["h50"]
    )
    summary = {
        "what": "Training subsets for the length runs; rules in experiment_03_length_vs_hardness/subsets.py",
        "settings": {**cfg, "effective_purposes": {a: subsets.purpose(a, cfg) for a in cfg["purposes"]}},
        "checks_passed": checks,
        "arms": subsets.balance(table),
        "csv_rows": len(table),
        "csv_columns": list(table.columns),
    }
    return table.to_csv(index=False, lineterminator="\n"), {SUMMARY: results.as_text(summary)}


def published_mismatch(csv_text: str) -> str | None:
    """Return why the built table is not the published one, or None if it is."""
    path = audit_dpo.config.input_path(PUBLISHED)
    if not path.exists():
        return f"{path} is missing; run `make data`"
    if path.read_bytes() != csv_text.encode("utf-8"):
        return f"the built table differs from the published one in {path}"
    return None


def main() -> None:
    """Write the summary to results/, after checking the table against the published one."""
    csv_text, files = build_all()
    problem = published_mismatch(csv_text)
    if problem:
        sys.exit(f"build_subsets: {problem}")
    results.write(files)
    sizes = {a: v["n"] for a, v in json.loads(files[SUMMARY])["arms"].items()}
    print(f"length subsets: {sizes}; matches the published table; wrote {SUMMARY}")


if __name__ == "__main__":
    main()
