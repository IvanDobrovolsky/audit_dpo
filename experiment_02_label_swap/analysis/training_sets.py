"""Count what each Experiment 2 method trains on: pairs from Selective DPO's hard and easy halves, and flipped labels."""

import logging

import pandas as pd

import audit_dpo.config
import audit_dpo.log
from experiment_02_label_swap import bundle, config

logger = logging.getLogger(__name__)

CLASSES = ("Reversed", "Confirmed", "Contested", "Missing")  # Experiment 1's class of each pair in the hard half


def pairs() -> pd.DataFrame:
    """Return the pairs the training sets are built from, with Experiment 1's slice and class of each panel pair."""
    panel = pd.read_parquet(audit_dpo.config.INPUTS["panel_pairs"].path, columns=["prompt_id", "slice", "cls"])
    return bundle.ranked_pairs().merge(panel, on="prompt_id", how="left", validate="1:1")


def composition(table: pd.DataFrame, method: str, column: str | None) -> dict[str, str | int]:
    """Return one method's pairs: how many, from which half, how many with flipped labels, its hard pairs by class."""
    kept = table if column is None else table[table[column].astype(bool)]
    hard = kept[kept.slice.eq(audit_dpo.config.H50)]
    flipped = int(kept.flip.sum()) if method == config.FLIPPED else 0
    counts = {"method": method, "pairs": len(kept), "hard_half": len(hard), "easy_half": len(kept) - len(hard)}
    return counts | {"flipped": flipped} | {f"hard_{c.lower()}": int(hard.cls.eq(c).sum()) for c in CLASSES}


def table_text() -> str:
    """Return results/training_sets.csv's text: one row per method."""
    table = pairs()
    rows = pd.DataFrame([composition(table, method, column) for method, column in config.METHODS.items()])
    return rows.to_csv(index=False, lineterminator="\n")


def main() -> None:
    """Write results/training_sets.csv."""
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS / "training_sets.csv"
    out.write_text(table_text(), encoding="utf-8")
    logger.info("wrote %s", out.relative_to(audit_dpo.config.REPO_ROOT).as_posix())


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
