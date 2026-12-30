"""Read the post-hoc methods by step 6's rule, in the one run it is fixed for: results/analysis_readings.csv."""

import logging

import pandas as pd

import audit_dpo.config
import audit_dpo.log
from audit_dpo.analysis import comparison, config
from audit_dpo.eval import score

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "analysis_readings.csv"


def confirmed(difference: float, ci95_high: float) -> str:
    """Return Confirmed DPO's reading from its LC minus Selective DPO's and the upper end of its 95% interval."""
    if difference >= 0:
        return "no sign that the Confirmed pairs hurt"
    return "the Confirmed pairs hurt" if ci95_high < 0 else "lower, within the interval"


def confirmed_flipped(lc: float, audit: float, selective: float, ci95_low: float) -> str:
    """Return Confirmed+Flipped DPO's reading from its LC, Audit and Selective DPO's, and its difference's lower end."""
    if lc <= audit:
        return "no gain on Audit DPO"
    if lc <= selective:
        return "gains on Audit DPO, trails Selective DPO"
    return "beats Selective DPO" if ci95_low > 0 else "ahead of Selective DPO, within the interval"


def run_readings(lc: pd.Series, gaps: pd.DataFrame) -> list[tuple[str, str, float, str]]:
    """Return each post-hoc method's baseline, measure and reading, from the run's LC win rates and differences."""
    audit, selective = (config.READING_THRESHOLDS[arm] for arm in ("audit_dpo", "selective_dpo"))
    gap = gaps.loc[("confirmed_dpo", "selective_dpo")]
    flipped, low = lc["confirmedflipped_dpo"], gaps.loc[("confirmedflipped_dpo", "selective_dpo"), "ci95_low"]
    return [
        ("confirmed_dpo", "selective_dpo", gap.difference, confirmed(gap.difference, gap.ci95_high)),
        ("confirmedflipped_dpo", "", flipped, confirmed_flipped(flipped, audit, selective, low)),
    ]


def rule_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Return a results table's rows of the one run step 6's rule is fixed for: its model, seed and judge."""
    model, seed, judge = config.READING_RUN
    return table[(table.model == model) & (table.seed == seed) & (table.judge == judge)]


def log_unread(runs: pd.DataFrame) -> None:
    """Log each other size and seed with post-hoc runs, which gets no reading until a rule for it is fixed."""
    model, seed, _ = config.READING_RUN
    post_hoc = runs[runs.arm.isin(list(audit_dpo.config.ADDED_BACK))][["model", "seed"]].drop_duplicates()
    if len(others := post_hoc[(post_hoc.model != model) | (post_hoc.seed != seed)]):
        logger.warning("no reading for the post-hoc runs of %s: no rule is fixed for them", others.to_dict("records"))


def readings(runs: pd.DataFrame, differences: pd.DataFrame) -> pd.DataFrame:
    """Return the readings of step 6's run; value is the LC, less the baseline's if one is named."""
    log_unread(runs)
    lc = rule_rows(runs).set_index("arm").ae_lc_win_rate
    if (found := lc.reindex(list(config.READING_THRESHOLDS)).to_dict()) != config.READING_THRESHOLDS:
        raise SystemExit(f"readings: step 6 fixed {config.READING_THRESHOLDS}, but its run's LC win rates are {found}")
    gaps = rule_rows(differences[differences.statistic == "ae_lc_win_rate"]).set_index(["arm", "baseline"])
    rows = [(*config.READING_RUN, *row) for row in run_readings(lc, gaps)]
    return pd.DataFrame(rows, columns=["model", "seed", "judge", "method", "baseline", "value", "reading"])


def table_text(runs: pd.DataFrame, differences: pd.DataFrame) -> str:
    """Return results/analysis_readings.csv's text from the benchmark scores and their differences."""
    return readings(runs, differences).round(6).to_csv(index=False, lineterminator="\n")


def main() -> None:
    """Write results/analysis_readings.csv from results/eval_benchmarks.csv and results/analysis_comparison.csv."""
    OUT.write_text(table_text(pd.read_csv(score.OUT), pd.read_csv(comparison.OUT)), encoding="utf-8", newline="\n")
    logger.info("wrote %s", OUT.relative_to(audit_dpo.config.REPO_ROOT).as_posix())


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
