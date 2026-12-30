"""Set each pair's Arena-Hard-Auto difference beside AlpacaEval LC's and MT-Bench's: results/analysis_direction.csv."""

import logging

import pandas as pd

import audit_dpo.config
import audit_dpo.log
from audit_dpo.analysis import comparison, config

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "analysis_direction.csv"
STATISTICS = {"lc": "ae_lc_win_rate", "mt": "mt_average", "ah": "ah_win_rate"}  # each column prefix's statistic
SIGNS = {"lc_as_mt": ("lc", "mt"), "ah_as_lc": ("ah", "lc"), "ah_as_mt": ("ah", "mt")}  # the differences each compares


def sign_as(difference: float, other: float) -> str:
    """Return how two differences' signs compare: same, opposite, zero (either is 0) or not run (either is missing)."""
    if pd.isna(difference) or pd.isna(other):
        return "not run"
    if difference == 0 or other == 0:
        return "zero"
    return "same" if (difference > 0) == (other > 0) else "opposite"


def pair_row(found: pd.DataFrame, pair: tuple[str, str]) -> dict[str, float | str | bool]:
    """Return a pair, its difference and 95% interval per statistic (NaN if not compared), their signs, completeness."""
    used = found.reindex([(*pair, statistic) for statistic in STATISTICS.values()])
    row = dict(zip(["arm", "baseline"], pair, strict=True))
    for short, line in zip(STATISTICS, used.itertuples(), strict=True):
        row |= {short: line.difference, f"{short}_ci95_low": line.ci95_low, f"{short}_ci95_high": line.ci95_high}
    signs = {name: sign_as(row[first], row[second]) for name, (first, second) in SIGNS.items()}
    return row | signs | {"complete": bool(used.complete.dropna().all())}  # every row used was judged in full


def direction(differences: pd.DataFrame) -> pd.DataFrame:
    """Return a row per model, seed, judge and pair of config.DIRECTION_PAIRS with an LC difference, in those orders."""
    rows = []
    for run, group in differences.groupby(comparison.RUN, sort=False):  # in the comparison file's order
        found = group.set_index(["arm", "baseline", "statistic"])
        pairs = [pair for pair in config.DIRECTION_PAIRS if (*pair, STATISTICS["lc"]) in found.index]
        rows += [dict(zip(comparison.RUN, run, strict=True)) | pair_row(found, pair) for pair in pairs]
    return pd.DataFrame(rows)


def table_text(differences: pd.DataFrame) -> str:
    """Return results/analysis_direction.csv's text from the arms' differences."""
    return direction(differences).round(6).to_csv(index=False, lineterminator="\n")


def main() -> None:
    """Write results/analysis_direction.csv from results/analysis_comparison.csv."""
    OUT.write_text(table_text(pd.read_csv(comparison.OUT)), encoding="utf-8", newline="\n")
    logger.info("wrote %s", OUT.relative_to(audit_dpo.config.REPO_ROOT).as_posix())


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
