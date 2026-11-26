"""Recompute the audit draw and every file in results/ from the pinned answers and the label files, and compare them."""

import io
import logging
import sys
from pathlib import Path

import pandas as pd

import audit_dpo.log
from experiment_01_judge_panel import audit, config, panel, score, wording

logger = logging.getLogger(__name__)

DRAWN = ["item_key", "part", "pi", "f", "tie"]  # the key's columns the draw fixes; its ids and A/B orders are random
SHEET = ["id", "instruction", "response_A", "response_B"]  # a label file without its labels


def read_text_csv(source: str | Path) -> pd.DataFrame:
    """Return a CSV's cells as exact strings, from CSV text or a file (read as bytes: line breaks stay as written)."""
    return pd.read_csv(io.StringIO(source) if isinstance(source, str) else source, dtype=str, keep_default_na=False)


def audit_checks() -> dict[str, bool]:
    """Return, for the key and each label file, whether it matches the audit recomputed from the pinned answers."""
    key = read_text_csv(config.LABELS / "key.csv")
    items = panel.panel_pairs()
    drawn = read_text_csv(audit.draw_key(score.pair_table(items, score.job_table(items))).to_csv(index=False))
    drawn, kept = (k[DRAWN].sort_values("item_key", ignore_index=True) for k in (drawn, key))
    checks = {"key.csv": drawn.equals(kept)}
    sheet = audit.label_rows(key, items)[SHEET]
    for author in config.AUTHORS:
        written = read_text_csv(config.LABELS / f"{author}.csv")
        checks[f"{author}.csv"] = written[SHEET].equals(sheet)
    return checks


def result_checks() -> dict[str, bool]:
    """Return, for each results file, whether it matches its text recomputed; a file no script writes differs."""
    files = score.result_files() | (wording.result_files() if (config.RESULTS / "wording.json").exists() else {})
    written = {path.name: path.read_bytes() for path in config.RESULTS.iterdir() if path.is_file()}
    return {name: name in files and written.get(name) == files[name].encode("utf-8") for name in files | written}


def main() -> int:
    """Log [same] or [differs] for the audit and each results file; return 0 if all match or none is written yet."""
    checks = {}
    if (config.LABELS / "key.csv").exists():
        checks |= {f"labels/{name}": same for name, same in audit_checks().items()}
    else:
        logger.info("experiment 1: no audit yet")
    if (config.RESULTS / "q1.json").exists():
        checks |= {f"results/{name}": same for name, same in result_checks().items()}
    else:
        logger.info("experiment 1: no results yet")
    for name, same in checks.items():
        logger.info("[%s] experiment_01_judge_panel/%s", "same" if same else "differs", name)
    return int(not all(checks.values()))


if __name__ == "__main__":
    audit_dpo.log.setup()
    sys.exit(main())
