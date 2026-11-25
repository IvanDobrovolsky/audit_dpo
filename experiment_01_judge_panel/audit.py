"""Draw the 100 audit pairs from the panel run into the three blank label files and the key, labels/key.csv."""

import logging
import secrets
import sys

import numpy as np
import pandas as pd

import audit_dpo.log
from audit_dpo import sampling
from audit_dpo.config import H50
from experiment_01_judge_panel import active_ppi, config, panel, score

logger = logging.getLogger(__name__)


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
    u = np.array([sampling.hash_int("audit-active", key) / 2**256 for key in h50.item_key])
    # Every Reversed pair has f = 1 and so the same size: the sum outside Part F is the same whichever pairs it took.
    return active_ppi.poisson_draw(u, sizes, config.N_AUDIT - int(in_f.sum()), ~in_f)


def draw_key(pairs: pd.DataFrame) -> pd.DataFrame:
    """Draw Parts F and A from H50 and return the key: one row per pair, with a random id and a random A/B order."""
    h50 = pairs[pairs.slice == H50].reset_index(drop=True)
    in_f, pi_f = draw_flip_check(h50)
    in_a, pi_a = draw_active(h50, in_f)
    drawn = in_f | in_a
    rows = h50[drawn].reset_index(drop=True)
    key = pd.DataFrame(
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
    return key.sort_values("id").reset_index(drop=True)


def label_rows(key: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Return the rows every author labels: the id, the instruction, the two answers in the key's order, no label."""
    p = items.set_index("item_key").loc[key.item_key]
    a_is_chosen = (key.order == config.CHOSEN_FIRST).to_numpy()
    chosen, rejected = p.chosen_text.to_numpy(), p.rejected_text.to_numpy()
    return pd.DataFrame(
        {
            "id": key.id,
            "instruction": p.instruction.to_numpy(),
            "response_A": np.where(a_is_chosen, chosen, rejected),
            "response_B": np.where(a_is_chosen, rejected, chosen),
            "label": "",
        }
    )


def main() -> None:
    """Draw the audit and write the label files and the key, unless the label files already have rows."""
    if not score.read_labels().empty:
        sys.exit("audit: the label files already have rows, so the audit was drawn; it is drawn once")
    items = panel.panel_pairs()
    jobs = score.job_table(items)
    if not jobs.status.isin(["ok", "rejected"]).all():
        sys.exit("audit: the panel run is not complete; run panel.py again first (the audit is drawn once)")
    key = draw_key(score.pair_table(items, jobs))
    sheet = label_rows(key, items).to_csv(index=False, lineterminator="\n")
    for author in config.AUTHORS:
        (config.LABELS / f"{author}.csv").write_bytes(sheet.encode("utf-8"))
    key.to_csv(config.LABELS / "key.csv", index=False, lineterminator="\n")
    logger.info("%s pairs drawn from the complete panel run", len(key))
    logger.info("each author labels with make rater; nobody opens %s until all are back", config.LABELS / "key.csv")


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
