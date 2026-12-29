"""Each AI judge's verdict on a pair from its two answer orders, and the five classes the figures sort pairs into."""

import numpy as np
import pandas as pd

from audit_dpo.panel import config

# A pair's net score: judges against the UF label in both orders, minus judges backing it in both; a split counts 0.
# With all six verdicts (3 judges x 2 orders) it is the verdicts against the label minus 3, so each class is a count of
# the six. Its ends are the panel's Confirmed and Reversed. Each class: its net scores, colour, and verdicts for-against.
CLASSES = {
    "Confirmed": ((-3,), "#0072B2", "6–0"),
    "Lean confirm": ((-2, -1), "#9CC4E2", "5–1, 4–2"),
    "Even": ((0,), "#E6E6E6", "3–3"),
    "Lean reverse": ((1, 2), "#F2B48A", "2–4, 1–5"),
    "Reversed": ((3,), "#D55E00", "0–6"),
}


def judge_verdicts(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return each judge's verdict over its two orders: C or R where they agree, S where they split, X if one is missing."""
    verdicts = {}
    for judge in config.JUDGES:
        o1, o2 = (pairs[f"v_{judge}_{order}"] for order in config.ORDERS)
        verdicts[judge] = np.where((o1 == "X") | (o2 == "X"), "X", np.where(o1 == o2, o1, "S"))
    return pd.DataFrame(verdicts, index=pairs.index)


def net(verdicts: pd.DataFrame) -> pd.Series:
    """Return each pair's net score: judges against the UF label minus judges backing it, from -3 to 3."""
    return (verdicts == "R").sum(axis=1) - (verdicts == "C").sum(axis=1)


def classes(scores: pd.Series) -> pd.Series:
    """Return each pair's class from its net score."""
    names = {score: name for name, (scores_in, _, _) in CLASSES.items() for score in scores_in}
    return scores.map(names)
