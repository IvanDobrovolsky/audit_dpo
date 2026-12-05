"""Count what each DPO method trains on: pairs from Selective DPO's difficult and easy halves, and flipped labels."""

import logging

import pandas as pd

import audit_dpo.config
import audit_dpo.log
from audit_dpo.train import bundle

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "analysis_composition.csv"

CLASSES = ("Reversed", "Confirmed", "Contested", "Missing")  # the panel's class of each pair in the difficult half


def pairs() -> pd.DataFrame:
    """Return the pairs the training sets are built from, with the panel's slice and class of each panel pair."""
    panel = pd.read_parquet(audit_dpo.config.INPUTS["panel_pairs"].path, columns=["prompt_id", "slice", "cls"])
    return bundle.ranked_pairs().merge(panel, on="prompt_id", how="left", validate="1:1")


def composition(table: pd.DataFrame, method: str, column: str | None) -> dict[str, str | int]:
    """Return one method's pairs: how many, from which half, how many flipped, its difficult pairs by class."""
    kept = table if column is None else table[table[column].astype(bool)]
    difficult = kept[kept.slice.eq(audit_dpo.config.H50)]
    flipped = int(kept.flip.sum()) if method == audit_dpo.config.FLIPPED else 0
    counts = {
        "method": method,
        "pairs": len(kept),
        "difficult_half": len(difficult),
        "easy_half": len(kept) - len(difficult),
    }
    return counts | {"flipped": flipped} | {f"difficult_{c.lower()}": int(difficult.cls.eq(c).sum()) for c in CLASSES}


def table_text() -> str:
    """Return results/analysis_composition.csv's text: one row per method."""
    table = pairs()
    rows = pd.DataFrame([composition(table, method, column) for method, column in audit_dpo.config.METHODS.items()])
    return rows.to_csv(index=False, lineterminator="\n")


def main() -> None:
    """Write results/analysis_composition.csv."""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(table_text(), encoding="utf-8", newline="\n")
    logger.info("wrote %s", OUT.relative_to(audit_dpo.config.REPO_ROOT).as_posix())


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
