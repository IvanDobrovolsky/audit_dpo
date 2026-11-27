"""Recompute the audit draw, results/ and the published tables from the pinned answers and the labels, and compare."""

import io
import logging
import sys
from pathlib import Path

import pandas as pd

import audit_dpo.config
import audit_dpo.log
from experiment_01_judge_panel import audit, config, panel, score

logger = logging.getLogger(__name__)

DRAWN = ["item_key", "part", "pi", "f", "tie"]  # the columns the draw fixes; its ids and A/B orders are random
SHEET = ["id", "instruction", "response_A", "response_B"]  # a label file without its labels


def read_text_csv(source: str | Path) -> pd.DataFrame:
    """Return a CSV's cells as exact strings, from CSV text or a file (read as bytes: line breaks stay as written)."""
    return pd.read_csv(io.StringIO(source) if isinstance(source, str) else source, dtype=str, keep_default_na=False)


def audit_checks() -> dict[str, bool]:
    """Return, for the draw and each label file, whether it matches the audit recomputed from the pinned answers."""
    draw = read_text_csv(config.LABELS / "audit_draw.csv")
    items = panel.panel_pairs()
    drawn = read_text_csv(
        audit.draw_audit(score.pair_table(items, score.complete_job_table(items))).to_csv(index=False)
    )
    drawn, kept = (k[DRAWN].sort_values("item_key", ignore_index=True) for k in (drawn, draw))
    checks = {"audit_draw.csv": drawn.equals(kept)}
    sheet = audit.label_rows(draw, items)[SHEET]
    for author in config.AUTHORS:
        written = read_text_csv(config.LABELS / f"{author}.csv")
        checks[f"{author}.csv"] = written[SHEET].equals(sheet)
    return checks


def result_checks() -> dict[str, bool]:
    """Return, for each results file and published table, whether it matches its recomputed bytes (a stray differs)."""
    results, tables = score.outputs()
    written = {path.name: path.read_bytes() for path in config.RESULTS.iterdir() if path.is_file()}
    same = {n: n in results and written.get(n) == results[n].encode("utf-8") for n in results | written}
    checks = {f"experiment_01_judge_panel/results/{n}": s for n, s in same.items()}
    repo = audit_dpo.config.INPUTS["panel"].repo
    return checks | {f"{repo}/{n}": config.TABLES[n].read_bytes() == data for n, data in tables.items()}


def main() -> int:
    """Log [same], [differs] or [missing] for the audit, the results and the tables; return 0 only if all match."""
    checks: dict[str, bool | None] = {}
    if (config.LABELS / "audit_draw.csv").exists():
        checks |= {f"experiment_01_judge_panel/labelling/{name}": same for name, same in audit_checks().items()}
    else:
        checks["experiment_01_judge_panel/labelling/audit_draw.csv"] = None
    if (config.RESULTS / "summary.json").exists():
        checks |= result_checks()
    else:
        checks["experiment_01_judge_panel/results/summary.json"] = None
    for name, same in checks.items():
        logger.info("[%s] %s", {True: "same", False: "differs", None: "missing"}[same], name)
    return int(not all(checks.values()))


if __name__ == "__main__":
    audit_dpo.log.setup()
    sys.exit(main())
