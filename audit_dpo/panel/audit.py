"""Draw the 100 audit pairs from the panel run into the three blank label files and annotations/audit_draw.csv."""

import io
import logging
import secrets
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import audit_dpo.log
from audit_dpo import sampling
from audit_dpo.config import H50
from audit_dpo.panel import active_ppi, config, judge, score

logger = logging.getLogger(__name__)

DRAWN = ["item_key", "part", "pi", "f", "tie"]  # the columns the draw fixes; its ids and A/B orders are random
SHEET = ["id", "instruction", "response_A", "response_B"]  # a label file without its labels


def draw_flip_check(h50: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return Part F as a mask over H50, drawn by hash rank from the Reversed pairs, and each pair's pi_F."""
    is_reversed = (h50.cls == "Reversed").to_numpy()
    pool = h50.item_key[is_reversed].tolist()
    n = min(config.N_FLIP_CHECK, len(pool))
    drawn = sampling.draw(pool, "audit-flip-check", n)
    return h50.item_key.isin(drawn).to_numpy(), np.where(is_reversed, n / max(len(pool), 1), 0.0)


def draw_active(h50: pd.DataFrame, in_f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return Part A as a mask over H50, the sequential Poisson draw outside Part F that fills the audit, and pi_A."""
    sizes = active_ppi.poisson_sizes(h50.f.to_numpy(np.float64), config.ACTIVE_FLOOR)
    u = np.array([sampling.hash_int("audit-active", item_key) / 2**256 for item_key in h50.item_key])
    # Every Reversed pair has f = 1 and so the same size: the sum outside Part F is the same whichever pairs it took.
    return active_ppi.poisson_draw(u, sizes, config.N_AUDIT - int(in_f.sum()), ~in_f)


def draw_audit(pairs: pd.DataFrame) -> pd.DataFrame:
    """Draw Parts F and A from H50 and return the draw: one row per pair, with a random id and a random A/B order."""
    h50 = pairs[pairs.slice == H50].reset_index(drop=True)
    in_f, pi_f = draw_flip_check(h50)
    in_a, pi_a = draw_active(h50, in_f)
    drawn = in_f | in_a
    rows = h50[drawn].reset_index(drop=True)
    # The ids and A/B orders are unseeded on purpose, so nobody can rebuild the draw from the public seed.
    draw = pd.DataFrame(
        {
            "id": [f"x{i:06d}" for i in secrets.SystemRandom().sample(range(10**6), len(rows))],
            "item_key": rows.item_key,
            "part": np.where(in_f[drawn], "F", "A"),
            "pi": (1 - (1 - pi_f) * (1 - pi_a))[drawn],
            "f": rows.f,
            "tie": rows.tie,
            "order": [secrets.choice(config.ORDERS) for _ in range(len(rows))],
        }
    )
    return draw.sort_values("id").reset_index(drop=True)


def label_rows(draw: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Return the rows every author labels: the id, the instruction, the two answers in the draw's order, no label."""
    p = items.set_index("item_key").loc[draw.item_key]
    a_is_chosen = (draw.order == config.CHOSEN_FIRST).to_numpy()
    chosen, rejected = p.chosen_text.to_numpy(), p.rejected_text.to_numpy()
    return pd.DataFrame(
        {
            "id": draw.id,
            "instruction": p.instruction.to_numpy(),
            "response_A": np.where(a_is_chosen, chosen, rejected),
            "response_B": np.where(a_is_chosen, rejected, chosen),
            "label": "",
        }
    )


def read_text_csv(source: str | Path) -> pd.DataFrame:
    """Return a CSV's cells as exact strings, from CSV text or a file (read as bytes: line breaks stay as written)."""
    return pd.read_csv(io.StringIO(source) if isinstance(source, str) else source, dtype=str, keep_default_na=False)


def checks() -> dict[Path, bool | None]:
    """Return, for the draw and each label file, whether it matches the audit recomputed from the pinned answers."""
    files = [config.LABELS / "audit_draw.csv", *(config.LABELS / f"{a}.csv" for a in config.AUTHORS)]
    if not all(path.exists() for path in files):
        return {path: path.exists() or None for path in files}
    draw = read_text_csv(config.LABELS / "audit_draw.csv")
    items = judge.panel_pairs()
    drawn = read_text_csv(draw_audit(score.pair_table(items, score.complete_job_table(items))).to_csv(index=False))
    drawn, kept = (k[DRAWN].sort_values("item_key", ignore_index=True) for k in (drawn, draw))
    same = {config.LABELS / "audit_draw.csv": drawn.equals(kept)}
    sheet = label_rows(draw, items)[SHEET]
    for author in config.AUTHORS:
        same[config.LABELS / f"{author}.csv"] = read_text_csv(config.LABELS / f"{author}.csv")[SHEET].equals(sheet)
    return same


def main() -> None:
    """Draw the audit and write the label files and the draw, unless the label files already have rows."""
    if not score.read_labels().empty:
        sys.exit("audit: the label files already have rows, so the audit was drawn; it is drawn once")
    items = judge.panel_pairs()
    draw = draw_audit(score.pair_table(items, score.complete_job_table(items)))
    sheet = label_rows(draw, items).to_csv(index=False, lineterminator="\n")
    for author in config.AUTHORS:
        (config.LABELS / f"{author}.csv").write_bytes(sheet.encode("utf-8"))
    draw.to_csv(config.LABELS / "audit_draw.csv", index=False, lineterminator="\n")
    logger.info("%s pairs drawn from the complete panel run", len(draw))
    logger.info("label with make panel-rater; nobody opens %s until all are back", config.LABELS / "audit_draw.csv")


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
