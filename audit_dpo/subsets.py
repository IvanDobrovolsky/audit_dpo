"""Training subsets for the length arms (docs/plan.md §3.5): Easy-50, Rand-50, Len-50 and Easy-Len-50.

Every arm has ``length_subsets.size`` pairs (|Easy-50| = 30,340) and comes from the same frame
(``frame.build_frame``, N = 60,679). The settings live in ``constants.yaml`` under ``length_subsets``.

- Easy-50: Selective DPO's kept half, i.e. the frame pairs not in H50.
- Rand-50: the first ``size`` pairs in hash order (``sampling.draw``).
- Len-50: Easy-50's length mix without its ranking. Pairs are put into cells (by default: length group x which
  answer is longer x chat/task). Each cell gets as many pairs as Easy-50 has there, taken in hash order from the
  whole frame, so Len-50 may share pairs with Easy-50.
- Easy-Len-50: in each length group, the easiest ceil(n/2) pairs by frame rank (0 = easiest).

Length is the character count of the chosen plus the rejected final answer (``lc + lr``), as in Experiment 3.
Length groups have equal counts: sort by (total, prompt_id), then the pair at position i is in group
(n_groups * i) // N. The only randomness is hash ranking (``audit_dpo/sampling.py``) with keys ``uf:<prompt_id>``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import constants, sampling
from .hashspec import hash_rows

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


def config() -> dict[str, Any]:
    """The ``length_subsets`` block of ``constants.yaml``."""
    return constants.load()["length_subsets"]


def purpose(arm: str, cfg: dict[str, Any]) -> str:
    """Hash purpose of a random arm: the base purpose for draw 0, ``<base>-d<k>`` for draw k >= 1."""
    base = cfg["purposes"][arm]
    k = int(cfg["draw"])
    if k < 0:
        raise ValueError(f"draw must be >= 0, got {k}")
    return base if k == 0 else f"{base}-d{k}"


def keys(prompt_id: pd.Series) -> pd.Series:
    """Hash-sampling keys ``uf:<prompt_id>`` (the key form in ``constants.yaml``, sampling section)."""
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
    picked = set(sampling.draw(key.tolist(), purpose_, size, seed=seed).primary)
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
        Boolean membership aligned with ``key``. Easy-50's pairs in a cell are part of the cell, so a quota never
        exceeds the cell size and the arm has exactly as many pairs as Easy-50.
    """
    if key.duplicated().any():
        raise ValueError("sampling keys must be unique")
    cols = list(cells.columns)
    quota = cells[in_easy50.to_numpy(dtype=bool)].groupby(cols).size().rename("quota").reset_index()
    walk = cells.reset_index(drop=True).assign(
        _h=[sampling.h(purpose_, k, seed) for k in key], _k=key.to_numpy(), _row=np.arange(len(key))
    )
    walk = walk.sort_values(["_h", "_k"], kind="mergesort").merge(quota, on=cols, how="left")  # keeps hash order
    walk["quota"] = walk["quota"].fillna(0).astype(np.int64)
    taken = walk.groupby(cols, sort=False).cumcount().to_numpy() < walk["quota"].to_numpy()
    mask = np.zeros(len(key), dtype=bool)
    mask[walk["_row"].to_numpy()[taken]] = True
    return pd.Series(mask, index=key.index, name="in_len50")


def easylen50(len_group: pd.Series, rank: pd.Series) -> pd.Series:
    """Easy-Len-50 membership: in each length group, the easiest ceil(n/2) pairs by frame rank (0 = easiest)."""
    if rank.duplicated().any():
        raise ValueError("rank must be unique")
    d = pd.DataFrame({"g": len_group.to_numpy(), "rank": rank.to_numpy()})
    position = d.sort_values("rank", kind="mergesort").groupby("g").cumcount().sort_index().to_numpy()
    n_in_group = d.groupby("g")["rank"].transform("size").to_numpy()
    return pd.Series(position < (n_in_group + 1) // 2, index=rank.index, name="in_easylen50")


def build(fr: pd.DataFrame, regime: pd.Series, cfg: dict[str, Any]) -> pd.DataFrame:
    """One row per frame pair with the length columns and a 0/1 column per arm, sorted by prompt_id.

    The rows are sorted by prompt_id, not by difficulty, so reading the file in order gives no easy-to-hard order.

    Args:
        fr: the frame from ``frame.build_frame`` (needs prompt_id, uf_row, rank, lc, lr, tie, in_h50).
        regime: ``task`` or ``chat`` per frame row (``uf_source.regime``), aligned with ``fr``.
        cfg: the ``length_subsets`` settings.
    """
    cell_vars = list(cfg["len50_cells"])
    if not cell_vars or set(cell_vars) - set(CELL_VARIABLES) or len(set(cell_vars)) != len(cell_vars):
        raise ValueError(f"len50_cells must be distinct names from {CELL_VARIABLES}, got {cell_vars}")
    if len(regime) != len(fr) or not regime.isin(["task", "chat"]).all():
        raise ValueError("regime must give 'task' or 'chat' for every frame row")
    t = pd.DataFrame(
        {
            "prompt_id": fr.prompt_id.to_numpy(),
            "uf_row": fr.uf_row.to_numpy(),
            "rank": fr["rank"].to_numpy(),
            "lc": fr.lc.to_numpy(),
            "lr": fr.lr.to_numpy(),
            "tie": fr.tie.to_numpy(dtype=bool),
            "in_easy50": ~fr.in_h50.to_numpy(dtype=bool),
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


def check(t: pd.DataFrame, cfg: dict[str, Any], n_frame: int, h50: int) -> dict[str, Any]:
    """Check every rule on a table from ``build``; raise ``AssertionError`` on the first failure.

    Returns:
        The checked numbers, for the summary.
    """
    size, n_groups, cell_vars = int(cfg["size"]), int(cfg["n_groups"]), list(cfg["len50_cells"])
    n = len(t)
    _require(n == n_frame, f"table has {n} rows, frame should have {n_frame}")
    _require(size == n - h50, f"size {size} != N - h50 = {n - h50}")
    _require(t.prompt_id.is_unique, "prompt_id is not unique")
    _require(sorted(t["rank"].tolist()) == list(range(n)), "rank is not 0..N-1")
    member = {a: t[f"in_{a}"].astype(bool) for a in ARMS}
    for a in ARMS:
        _require(int(member[a].sum()) == size, f"{a} has {int(member[a].sum())} pairs, expected {size}")
    _require(set(t.loc[member["easy50"], "rank"]) == set(range(size)), "Easy-50 is not the easiest `size` pairs")

    # Length groups: 0..G-1, sizes differ by at most one, and no group is longer than the next one.
    g_size = t.groupby("len_group").size()
    _require(g_size.index.tolist() == list(range(n_groups)), f"length groups are not 0..{n_groups - 1}")
    _require(int(g_size.max() - g_size.min()) <= 1, f"length group sizes are unequal: {g_size.tolist()}")
    g_lo, g_hi = t.groupby("len_group").total.min(), t.groupby("len_group").total.max()
    _require(bool((g_hi.to_numpy()[:-1] <= g_lo.to_numpy()[1:]).all()), "length groups overlap in total length")

    # Rand-50: exactly the first `size` keys in hash order.
    order = sampling.ranked(keys(t.prompt_id).tolist(), purpose("rand50", cfg), cfg["seed"])
    _require(set(keys(t.prompt_id[member["rand50"]])) == set(order[:size]), "Rand-50 is not the hash-order prefix")

    # Len-50: the same count per cell as Easy-50, and in every cell the taken pairs come first in hash order.
    q_easy = t[member["easy50"]].groupby(cell_vars).size()
    q_len = t[member["len50"]].groupby(cell_vars).size()
    _require(q_easy.to_dict() == q_len.to_dict(), "Len-50 cell counts differ from Easy-50's")
    h = pd.Series([sampling.h(purpose("len50", cfg), k, cfg["seed"]) for k in keys(t.prompt_id)], index=t.index)
    d = t[cell_vars].assign(_h=h, _in=member["len50"])
    for cell, g in d.groupby(cell_vars):
        taken, left = g[g._in], g[~g._in]
        if len(taken) and len(left):
            _require(taken._h.max() < left._h.min(), f"Len-50 cell {cell}: a skipped pair comes before a taken one")

    # Easy-Len-50: ceil(n/2) per length group, and every kept pair is easier than every dropped one in its group.
    for grp, g in t.groupby("len_group"):
        kept, dropped = g[member["easylen50"][g.index]], g[~member["easylen50"][g.index]]
        _require(len(kept) == (len(g) + 1) // 2, f"Easy-Len-50 group {grp}: {len(kept)} kept, expected ceil(n/2)")
        _require(kept["rank"].max() < dropped["rank"].min(), f"Easy-Len-50 group {grp}: a harder pair was kept")

    return {
        "n_frame": n,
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


def balance(t: pd.DataFrame) -> dict[str, Any]:
    """Per-arm numbers for reading the arms side by side (reported, not asserted)."""
    member = {a: t[f"in_{a}"].astype(bool) for a in ARMS}
    groups = range(int(t.len_group.max()) + 1)
    out = {}
    for a in ARMS:
        s = t[member[a]]
        decided = s[(s.tie == 0) & (s.lc != s.lr)]  # Experiment 3's chosen-longer base: no score tie, unequal lengths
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
