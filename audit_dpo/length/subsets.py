"""Pick the four training subsets of the length runs (Easy-50, Rand-50, Len-50, Easy-Len-50), check them, summarise them."""

import json
import logging
import sys

import numpy as np
import pandas as pd
from pydantic import JsonValue
from scipy.stats import ks_2samp

import audit_dpo.config
import audit_dpo.log
from audit_dpo import sampling, ultrafeedback
from audit_dpo.length import config, difficulty

logger = logging.getLogger(__name__)

ARMS = ["easy50", "rand50", "len50", "easylen50"]
COLUMNS = ["prompt_id", "uf_row", "rank", "lc", "lr", "total", "len_group", "longer", "regime", "tie"]
COLUMNS += [f"in_{arm}" for arm in ARMS]


def purpose(subset: str) -> str:
    """Return the sampling purpose of a random subset: its name, or ``<name>-d<k>`` for redraw k = config.DRAW."""
    return f"{subset}-d{config.DRAW}" if config.DRAW else subset


def length_groups(t: pd.DataFrame) -> pd.Series:
    """Return N_GROUPS equal-count length groups: pair i of n by (total, prompt_id) is in group N_GROUPS * i // n."""
    n = len(t)
    by_length = t.sort_values(["total", "prompt_id"]).index
    return pd.Series(config.N_GROUPS * np.arange(n) // n, index=by_length).reindex(t.index)


def len50(t: pd.DataFrame, key: pd.Series) -> pd.Series:
    """Return Len-50: in each cell of config.LEN50_CELLS, as many pairs as Easy-50 has there, lowest hash first."""
    quota = t.groupby(config.LEN50_CELLS).in_easy50.transform("sum")
    by_hash = t.assign(h=[sampling.hash_hex(purpose("len50"), k) for k in key]).sort_values("h")
    place = by_hash.groupby(config.LEN50_CELLS).cumcount().reindex(t.index)  # 0 = the lowest hash in the pair's cell
    return place < quota


def easylen50(t: pd.DataFrame) -> pd.Series:
    """Return Easy-Len-50: in each length group, the easiest ceil(n/2) pairs by rank."""
    place = t.sort_values("rank").groupby("len_group").cumcount().reindex(t.index)  # 0 = the easiest in the group
    half = (t.groupby("len_group")["rank"].transform("size") + 1) // 2
    return place < half


def table(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return one row per ranked pair with its length columns and a 0/1 column per subset, sorted by prompt_id."""
    t = pairs[["prompt_id", "uf_row", "rank", "lc", "lr", "regime", "tie"]].reset_index(drop=True)
    t["in_easy50"] = ~pairs.in_h50.to_numpy()  # Selective DPO's kept half
    t["total"] = t.lc + t.lr
    t["len_group"] = length_groups(t)
    t["longer"] = np.select([t.lc > t.lr, t.lc < t.lr], ["chosen", "rejected"], "equal")
    key = "uf:" + t.prompt_id
    t["in_rand50"] = key.isin(sampling.draw(key, purpose("rand50"), int(t.in_easy50.sum())))
    t["in_len50"] = len50(t, key)
    t["in_easylen50"] = easylen50(t)
    t = t.astype({column: np.int64 for column in ["tie", *[f"in_{arm}" for arm in ARMS]]})
    return t.sort_values("prompt_id").reset_index(drop=True)[COLUMNS]


def layout(t: pd.DataFrame) -> dict[str, JsonValue]:
    """Return the table's size, its length groups and its Len-50 cells, as the summary records them."""
    groups = t.groupby("len_group").total
    cells = t.groupby(config.LEN50_CELLS).in_easy50.sum()
    return {
        "n_frame": len(t),
        "size": int(t.in_easy50.sum()),
        "length_group_sizes": groups.size().tolist(),
        "length_group_total_min": groups.min().tolist(),
        "length_group_total_max": groups.max().tolist(),
        "len50_cells": {
            "variables": config.LEN50_CELLS,
            "n_cells_nonempty": len(cells),
            "n_cells_zero_quota": int((cells == 0).sum()),
        },
    }


def balance(t: pd.DataFrame) -> dict[str, JsonValue]:
    """Return per-subset numbers for reading the subsets side by side: overlaps, lengths, regimes and ties."""
    member = {arm: t[f"in_{arm}"] == 1 for arm in ARMS}
    easy_total = t.total[member["easy50"]]
    out: dict[str, JsonValue] = {}
    for arm in ARMS:
        s = t[member[arm]]
        decided = s[(s.tie == 0) & (s.lc != s.lr)]  # the chosen-longer base
        chosen_longer = decided.lc > decided.lr
        out[arm] = {
            "n": len(s),
            "overlap": {other: int((member[arm] & member[other]).sum()) for other in ARMS if other != arm},
            "per_length_group": s.groupby("len_group").size().reindex(range(config.N_GROUPS), fill_value=0).tolist(),
            "median_total": float(s.total.median()),
            "mean_total": round(float(s.total.mean()), 1),
            "ks_total_vs_easy50": round(float(ks_2samp(s.total, easy_total).statistic), 4),
            "task_share": difficulty.share(s.regime == "task"),
            "score_tie_share": difficulty.share(s.tie == 1),
            "empty_chosen": int((s.lc == 0).sum()),
            "empty_rejected": int((s.lr == 0).sum()),
            "chosen_longer_share": {r: difficulty.share(chosen_longer[decided.regime == r]) for r in ["chat", "task"]},
        }
    return out


SUMMARY = audit_dpo.config.RESULTS / "length_subsets.json"


def build() -> tuple[str, str]:
    """Return the training table as CSV text and its summary as JSON text."""
    pairs = ultrafeedback.load_ranked_pairs()
    pairs["regime"] = ultrafeedback.regime(ultrafeedback.sources(pairs.instruction))
    t = table(pairs)
    random_subsets = ["rand50", "len50"]
    summary = {
        "what": "Training subsets for the length runs; rules in audit_dpo/length/subsets.py",
        "settings": {
            "version": 1,
            "seed": audit_dpo.config.SEED,
            "size": int(t.in_easy50.sum()),
            "n_groups": config.N_GROUPS,
            "len50_cells": config.LEN50_CELLS,
            "draw": config.DRAW,
            "effective_purposes": {subset: purpose(subset) for subset in random_subsets},
        },
        "checks_passed": layout(t),
        "arms": balance(t),
        "csv_rows": len(t),
        "csv_columns": list(t.columns),
    }
    return t.to_csv(index=False, lineterminator="\n"), json.dumps(summary, indent=1, ensure_ascii=False) + "\n"


def main() -> None:
    """Build the table and its summary, compare the table with the published one, and write the summary."""
    table, summary = build()
    if audit_dpo.config.INPUTS["length_subsets"].path.read_bytes() != table.encode("utf-8"):
        sys.exit("subsets: the built table differs from the published one; publish it with make length-publish")
    SUMMARY.write_bytes(summary.encode("utf-8"))
    logger.info(
        "the built table is the published one; wrote %s", SUMMARY.relative_to(audit_dpo.config.REPO_ROOT).as_posix()
    )


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
