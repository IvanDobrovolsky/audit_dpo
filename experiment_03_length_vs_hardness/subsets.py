"""The four training subsets of the length runs: Easy-50, Rand-50, Len-50 and Easy-Len-50."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from audit_dpo import sampling
from audit_dpo.hashing import JSON, hash_rows
from experiment_03_length_vs_hardness import config  # a bare "import config" finds Experiment 1's in the tests

ARMS = ("easy50", "rand50", "len50", "easylen50")
CELL_VARIABLES = ("len_group", "longer", "regime")
TABLE_COLUMNS = [
    "prompt_id",
    "uf_row",
    "rank",
    "lc",
    "lr",
    "total",
    "len_group",
    "longer",
    "regime",
    "tie",
    *[f"in_{a}" for a in ARMS],
]


class Config(TypedDict):
    """The length-subset settings, as the summary and the manifest record them."""

    version: int
    seed: str
    size: int
    n_groups: int
    len50_cells: list[str]
    draw: int
    purposes: dict[str, str]


def settings() -> Config:
    """Return the settings in ``config.py`` as one dict, in the order the summary records them."""
    return {
        "version": config.VERSION,
        "seed": config.SEED,
        "size": config.SIZE,
        "n_groups": config.N_GROUPS,
        "len50_cells": list(config.LEN50_CELLS),
        "draw": config.DRAW,
        "purposes": dict(config.PURPOSES),
    }


def purpose(subset: str, cfg: Config) -> str:
    """Hash purpose of a random subset: the base purpose for draw 0, ``<base>-d<k>`` for draw k >= 1."""
    base = cfg["purposes"][subset]
    k = int(cfg["draw"])
    if k < 0:
        raise ValueError(f"draw must be >= 0, got {k}")
    return base if k == 0 else f"{base}-d{k}"


def keys(prompt_id: pd.Series) -> pd.Series:
    """Return the hash-sampling keys ``uf:<prompt_id>``; hash ranking is the only randomness in the subsets."""
    return "uf:" + prompt_id.astype(str)


def length_groups(total: pd.Series, prompt_id: pd.Series, n_groups: int) -> pd.Series:
    """Equal-count length groups 0..n_groups-1, aligned with ``total``.

    Pairs are sorted by (total, prompt_id) and the pair at position i gets group (n_groups * i) // N. Group sizes
    therefore differ by at most one, and pairs with the same total at a group edge are split by prompt_id.
    """
    n = len(total)
    if n_groups < 1 or n < n_groups:
        raise ValueError(f"need 1 <= n_groups <= N, got n_groups={n_groups}, N={n}")
    if prompt_id.duplicated().any():
        raise ValueError("prompt_id must be unique")
    order = (
        pd.DataFrame({"total": total.to_numpy(), "prompt_id": prompt_id.to_numpy()})
        .sort_values(["total", "prompt_id"], kind="mergesort")
        .index.to_numpy()
    )
    groups = np.empty(n, dtype=np.int64)
    groups[order] = (n_groups * np.arange(n, dtype=np.int64)) // n
    return pd.Series(groups, index=total.index, name="len_group")


def longer(lc: pd.Series, lr: pd.Series) -> pd.Series:
    """Which answer is longer in characters: ``chosen``, ``rejected`` or ``equal``."""
    values = np.select([lc.to_numpy() > lr.to_numpy(), lc.to_numpy() < lr.to_numpy()], ["chosen", "rejected"], "equal")
    return pd.Series(values, index=lc.index, name="longer")


def rand50(key: pd.Series, size: int, purpose_: str, seed: str) -> pd.Series:
    """Rand-50 membership: the first ``size`` keys in hash order."""
    picked = set(sampling.draw(key.tolist(), purpose_, size, seed=seed))
    return pd.Series(key.isin(picked).to_numpy(), index=key.index, name="in_rand50")


def len50(cells: pd.DataFrame, in_easy50: pd.Series, key: pd.Series, purpose_: str, seed: str) -> pd.Series:
    """Len-50 membership: in each cell, as many pairs as Easy-50 has there, taken in hash order.

    Args:
        cells: one column per cell variable, aligned with ``key``.
        in_easy50: Easy-50 membership; its count in a cell is that cell's quota.
        key: hash-sampling keys, unique.
        purpose_: hash purpose of the draw.
        seed: hash seed.

    Returns:
        Boolean membership aligned with ``key``. Pairs are drawn from all the pairs, Easy-50's included, so a quota
        never exceeds the cell size, Len-50 has exactly as many pairs as Easy-50, and Len-50 may share pairs with it.
    """
    if key.duplicated().any():
        raise ValueError("sampling keys must be unique")
    cols = list(cells.columns)
    quota = cells[in_easy50.to_numpy(dtype=bool)].groupby(cols).size().rename("quota").reset_index()
    walk = cells.reset_index(drop=True).assign(
        _h=[sampling.hash_hex(purpose_, k, seed) for k in key], _k=key.to_numpy(), _row=np.arange(len(key))
    )
    walk = walk.sort_values(["_h", "_k"], kind="mergesort").merge(quota, on=cols, how="left")  # keeps hash order
    walk["quota"] = walk["quota"].fillna(0).astype(np.int64)
    taken = walk.groupby(cols, sort=False).cumcount().to_numpy() < walk["quota"].to_numpy()
    mask = np.zeros(len(key), dtype=bool)
    mask[walk["_row"].to_numpy()[taken]] = True
    return pd.Series(mask, index=key.index, name="in_len50")


def easylen50(len_group: pd.Series, rank: pd.Series) -> pd.Series:
    """Easy-Len-50 membership: in each length group, the easiest ceil(n/2) pairs by rank (0 = easiest)."""
    if rank.duplicated().any():
        raise ValueError("rank must be unique")
    d = pd.DataFrame({"g": len_group.to_numpy(), "rank": rank.to_numpy()})
    position = d.sort_values("rank", kind="mergesort").groupby("g").cumcount().sort_index().to_numpy()
    n_in_group = d.groupby("g")["rank"].transform("size").to_numpy()
    return pd.Series(position < (n_in_group + 1) // 2, index=rank.index, name="in_easylen50")


def build(pairs: pd.DataFrame, regime: pd.Series, cfg: Config) -> pd.DataFrame:
    """Return one row per ranked pair with the length columns and a 0/1 column per subset, sorted by prompt_id.

    Easy-50 is the pairs not in H50. Length ``total`` is the characters of the chosen plus the rejected final
    answer (``lc + lr``). Rows are sorted by prompt_id, not by difficulty, so the file in order is not easy-to-hard.

    Args:
        pairs: the ranked pairs from ``ultrafeedback.load_ranked_pairs`` (needs prompt_id, uf_row, rank, lc, lr, tie,
            in_h50).
        regime: ``task`` or ``chat`` per pair (``ultrafeedback.regime``), aligned with ``pairs``.
        cfg: the settings, as ``settings()`` returns them.
    """
    cell_vars = list(cfg["len50_cells"])
    if not cell_vars or set(cell_vars) - set(CELL_VARIABLES) or len(set(cell_vars)) != len(cell_vars):
        raise ValueError(f"len50_cells must be distinct names from {CELL_VARIABLES}, got {cell_vars}")
    if len(regime) != len(pairs) or not regime.isin(["task", "chat"]).all():
        raise ValueError("regime must give 'task' or 'chat' for every pair")
    t = pd.DataFrame(
        {
            "prompt_id": pairs.prompt_id.to_numpy(),
            "uf_row": pairs.uf_row.to_numpy(),
            "rank": pairs["rank"].to_numpy(),
            "lc": pairs.lc.to_numpy(),
            "lr": pairs.lr.to_numpy(),
            "tie": pairs.tie.to_numpy(dtype=bool),
            "in_easy50": ~pairs.in_h50.to_numpy(dtype=bool),
        }
    )
    t["total"] = t.lc + t.lr
    t["len_group"] = length_groups(t.total, t.prompt_id, int(cfg["n_groups"]))
    t["longer"] = longer(t.lc, t.lr)
    t["regime"] = regime.to_numpy()
    key = keys(t.prompt_id)
    t["in_rand50"] = rand50(key, int(cfg["size"]), purpose("rand50", cfg), cfg["seed"])
    t["in_len50"] = len50(t[cell_vars], t.in_easy50, key, purpose("len50", cfg), cfg["seed"])
    t["in_easylen50"] = easylen50(t.len_group, t["rank"])
    for col in ["tie", *[f"in_{a}" for a in ARMS]]:
        t[col] = t[col].astype(np.int64)
    return t.sort_values("prompt_id", kind="mergesort").reset_index(drop=True)[TABLE_COLUMNS]


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)


def check(t: pd.DataFrame, cfg: Config, n_pairs: int, h50: int) -> dict[str, JSON]:
    """Check every rule on a table from ``build``; raise ``AssertionError`` on the first failure.

    Returns:
        The checked numbers, for the summary.
    """
    size, n_groups, cell_vars = int(cfg["size"]), int(cfg["n_groups"]), list(cfg["len50_cells"])
    n = len(t)
    _require(n == n_pairs, f"table has {n} rows, expected {n_pairs}")
    _require(size == n - h50, f"size {size} != N - h50 = {n - h50}")
    _require(t.prompt_id.is_unique, "prompt_id is not unique")
    _require(sorted(t["rank"].tolist()) == list(range(n)), "rank is not 0..N-1")
    member = {a: t[f"in_{a}"].astype(bool) for a in ARMS}
    for a in ARMS:
        _require(int(member[a].sum()) == size, f"{a} has {int(member[a].sum())} pairs, expected {size}")
    _require(set(t.loc[member["easy50"], "rank"]) == set(range(size)), "Easy-50 is not the easiest `size` pairs")

    g_size = t.groupby("len_group").size()
    _require(g_size.index.tolist() == list(range(n_groups)), f"length groups are not 0..{n_groups - 1}")
    _require(int(g_size.max() - g_size.min()) <= 1, f"length group sizes are unequal: {g_size.tolist()}")
    g_lo, g_hi = t.groupby("len_group").total.min(), t.groupby("len_group").total.max()
    _require(bool((g_hi.to_numpy()[:-1] <= g_lo.to_numpy()[1:]).all()), "length groups overlap in total length")

    order = sampling.ranked(keys(t.prompt_id).tolist(), purpose("rand50", cfg), cfg["seed"])
    _require(set(keys(t.prompt_id[member["rand50"]])) == set(order[:size]), "Rand-50 is not the hash-order prefix")

    q_easy = t[member["easy50"]].groupby(cell_vars).size()
    q_len = t[member["len50"]].groupby(cell_vars).size()
    _require(q_easy.to_dict() == q_len.to_dict(), "Len-50 cell counts differ from Easy-50's")
    h = pd.Series([sampling.hash_hex(purpose("len50", cfg), k, cfg["seed"]) for k in keys(t.prompt_id)], index=t.index)
    d = t[cell_vars].assign(_h=h, _in=member["len50"])
    for cell, g in d.groupby(cell_vars):
        taken, left = g[g._in], g[~g._in]
        if len(taken) and len(left):
            _require(taken._h.max() < left._h.min(), f"Len-50 cell {cell}: a skipped pair comes before a taken one")

    for grp, g in t.groupby("len_group"):
        kept, dropped = g[member["easylen50"][g.index]], g[~member["easylen50"][g.index]]
        _require(len(kept) == (len(g) + 1) // 2, f"Easy-Len-50 group {grp}: {len(kept)} kept, expected ceil(n/2)")
        _require(kept["rank"].max() < dropped["rank"].min(), f"Easy-Len-50 group {grp}: a harder pair was kept")

    return {
        "n_frame": n,  # the key the recorded summaries use
        "size": size,
        "length_group_sizes": g_size.tolist(),
        "length_group_total_min": g_lo.tolist(),
        "length_group_total_max": g_hi.tolist(),
        "len50_cells": {
            "variables": cell_vars,
            "n_cells_nonempty": int(len(t.groupby(cell_vars))),
            "n_cells_zero_quota": int(len(t.groupby(cell_vars)) - len(q_easy)),
        },
    }


def _share(mask: pd.Series) -> float | None:
    return round(float(mask.mean()), 4) if len(mask) else None


def balance(t: pd.DataFrame) -> dict[str, dict[str, JSON]]:
    """Return per-subset numbers for reading the subsets side by side (reported, not asserted)."""
    member = {a: t[f"in_{a}"].astype(bool) for a in ARMS}
    groups = range(int(t.len_group.max()) + 1)
    out = {}
    for a in ARMS:
        s = t[member[a]]
        decided = s[(s.tie == 0) & (s.lc != s.lr)]  # Experiment 3's chosen-longer base
        out[a] = {
            "n": int(len(s)),
            "pairs_sha256": hash_rows(sorted(s.prompt_id.tolist()))["rows_sha256"],
            "overlap": {b: int((member[a] & member[b]).sum()) for b in ARMS if b != a},
            "per_length_group": s.groupby("len_group").size().reindex(groups, fill_value=0).tolist(),
            "median_total": float(s.total.median()),
            "mean_total": round(float(s.total.mean()), 1),
            "ks_total_vs_easy50": round(float(ks_2samp(s.total, t[member["easy50"]].total).statistic), 4),
            "task_share": _share(s.regime == "task"),
            "score_tie_share": _share(s.tie == 1),
            "empty_chosen": int((s.lc == 0).sum()),
            "empty_rejected": int((s.lr == 0).sum()),
            "chosen_longer_share": {
                r: _share(decided[decided.regime == r].lc > decided[decided.regime == r].lr) for r in ("chat", "task")
            },
        }
    return out
