"""Recompute every results file and published table from the pinned inputs, and compare each with its file."""

import io
import logging
import sys
from pathlib import Path

import pandas as pd

import audit_dpo.config
import audit_dpo.eval.score
import audit_dpo.figures.audit
import audit_dpo.figures.difficulty_map
import audit_dpo.figures.docs_tables
import audit_dpo.figures.engineering
import audit_dpo.figures.eval_table
import audit_dpo.figures.length
import audit_dpo.figures.overview
import audit_dpo.figures.rank_agreement
import audit_dpo.huggingface
import audit_dpo.log
import audit_dpo.panel.config
import audit_dpo.panel.score
from audit_dpo.analysis import agreement, comparison, composition, direction, readings
from audit_dpo.eval import jobs
from audit_dpo.length import difficulty, subsets
from audit_dpo.panel import audit
from audit_dpo.train import bundle

logger = logging.getLogger(__name__)

MARK = {True: "same", False: "differs", None: "missing"}


def panel_outputs() -> dict[Path, str | bytes]:
    """Return the panel's results and its two published tables."""
    results, tables = audit_dpo.panel.score.outputs()
    published = {audit_dpo.panel.config.TABLES[name]: data for name, data in tables.items()}
    computed = {audit_dpo.config.RESULTS / name: text for name, text in results.items()}
    return computed | published


def length_outputs() -> dict[Path, str | bytes]:
    """Return the length step's results and its published subset table."""
    table, summary = subsets.build()
    pinned = audit_dpo.config.INPUTS["length_subsets"].path
    return {difficulty.OUT: difficulty.report(), subsets.SUMMARY: summary, pinned: table}


def train_outputs() -> dict[Path, str | bytes]:
    """Return the published training sets' manifest, rebuilt from the pinned inputs."""
    return {audit_dpo.config.INPUTS["training_sets"].path: bundle.manifest(*bundle.built())}


def eval_outputs() -> dict[Path, str | bytes]:
    """Return the benchmark results and the analyses, from the pinned replies, judge calls and per-pair losses."""
    runs = audit_dpo.config.REVISIONS["eval"].folder
    gamed = pd.read_csv(audit_dpo.config.INPUTS["alpaca_eval_gamed"].path)
    tables, results = audit_dpo.eval.score.score_all(runs, jobs.pulled(runs), gamed)
    scores, differences = audit_dpo.eval.score.results_text(results), comparison.differences_text(tables, gamed)
    scored, compared = (pd.read_csv(io.StringIO(text)) for text in (scores, differences))
    return {
        audit_dpo.eval.score.OUT: scores,
        comparison.OUT: differences,
        readings.OUT: readings.table_text(scored, compared),
        direction.OUT: direction.table_text(compared),
        **agreement.outputs(runs),
        composition.OUT: composition.table_text(),
    }


def figure_outputs() -> dict[Path, str | bytes]:
    """Return every figure and the result tables of docs/overview.md, drawn from the results files."""
    scripts = (
        audit_dpo.figures.overview,
        audit_dpo.figures.engineering,
        audit_dpo.figures.difficulty_map,
        audit_dpo.figures.length,
        audit_dpo.figures.audit,
        audit_dpo.figures.eval_table,
        audit_dpo.figures.rank_agreement,
    )
    figures = {path: data for script in scripts for path, data in script.figures().items()}
    return figures | audit_dpo.figures.docs_tables.outputs()


def compare(files: dict[Path, str | bytes]) -> dict[Path, bool | None]:
    """Return per file whether it holds its recomputed bytes (None if missing), and False for any other results file."""
    data = {path: x.encode("utf-8") if isinstance(x, str) else x for path, x in files.items()}
    same = {path: path.read_bytes() == x if path.exists() else None for path, x in data.items()}
    results = audit_dpo.config.RESULTS
    strays = (p for p in results.iterdir() if p.is_file() and p not in data and not p.name.startswith("."))
    return same | {path: False for path in strays}


def main() -> int:
    """Log [same], [differs] or [missing] for the audit files, results, published tables and docs; 0 if all match."""
    audit_dpo.huggingface.main()  # downloads only the pinned inputs data/ lacks
    checks = audit.checks() | compare(
        panel_outputs() | length_outputs() | train_outputs() | eval_outputs() | figure_outputs()
    )
    for path, same in checks.items():
        logger.info("[%s] %s", MARK[same], path.relative_to(audit_dpo.config.REPO_ROOT).as_posix())
    return int(not all(checks.values()))


if __name__ == "__main__":
    audit_dpo.log.setup()
    sys.exit(main())
