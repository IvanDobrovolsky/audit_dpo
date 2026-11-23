"""UltraFeedback sampling frame and strata (protocol v1.2 §2.2) and the UF controls (§2.5).

Steps:
1. Load UF-binarized ``train_prefs`` (61,135 rows); assert every row is single-turn
   (user, assistant) with the user turn equal to ``prompt`` in both chosen and rejected.
2. Drop the 22 rows of the 11 prompt_ids that occur twice.
3. Join the SelectiveDPO learning-order file one-to-one (N = 60,679). Every UF id missing from the
   selector must be an identical-text pair (Gao's identical-text filter).
4. Stable-sort by (exact learning_order string, prompt_id); higher = harder. The string order equals
   the exact numeric order because every value has the form ``0.<digits>`` without trailing zeros
   (asserted, and cross-checked against ``Decimal``). E20 = first 12,135, H20 = last 12,135,
   H50 = last 30,339; no learning_order tie may span a boundary.
5. Text is kept byte-exact; ``lc``/``lr`` = ``len()`` of the final assistant message.

Controls: C-empty = frame pairs whose UF-chosen response is empty; the C-null pool = non-empty
identical-text pairs (all outside the frame, because the selector drops them).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import constants

LO_FORMAT = re.compile(r"^0\.\d*[1-9]$")
SLICES = ("E20", "H20")


def load_uf(path: str | Path) -> pd.DataFrame:
    """UF-binarized rows with byte-exact texts; ``uf_row`` is the row index in the source file."""
    tb = pq.read_table(path, columns=["prompt", "prompt_id", "chosen", "rejected", "score_chosen", "score_rejected"])
    recs = []
    for i, r in enumerate(tb.to_pylist()):
        ch, rj = r["chosen"], r["rejected"]
        if not (len(ch) == 2 and len(rj) == 2):
            raise AssertionError(f"row {i}: not single-turn")
        if [m["role"] for m in ch] != ["user", "assistant"] or [m["role"] for m in rj] != ["user", "assistant"]:
            raise AssertionError(f"row {i}: unexpected roles")
        if not (ch[0]["content"] == rj[0]["content"] == r["prompt"]):
            raise AssertionError(f"row {i}: user turn differs from prompt")
        recs.append(
            {
                "uf_row": i,
                "prompt_id": r["prompt_id"],
                "instruction": r["prompt"],
                "chosen_text": ch[1]["content"],
                "rejected_text": rj[1]["content"],
                "score_chosen": r["score_chosen"],
                "score_rejected": r["score_rejected"],
            }
        )
    df = pd.DataFrame.from_records(recs)
    df["lc"] = df.chosen_text.str.len()
    df["lr"] = df.rejected_text.str.len()
    df["identical_text"] = df.chosen_text == df.rejected_text
    return df


def load_selector(path: str | Path) -> pd.DataFrame:
    """prompt_id and the exact learning_order string (no float parsing)."""
    return load_selector_df(
        pd.read_csv(path, usecols=["prompt_id", "learning_order"], dtype=str, keep_default_na=False)
    )


def load_selector_df(sel: pd.DataFrame) -> pd.DataFrame:
    """Validate a selector table.

    Ids must be unique, and every learning_order must be ``0.<digits>`` without trailing zeros, so string
    order equals exact numeric order and string equality equals numeric equality.
    """
    sel = sel[["prompt_id", "learning_order"]].astype(str)
    if sel.prompt_id.duplicated().any():
        raise AssertionError("selector prompt_id not unique")
    bad = ~sel.learning_order.map(lambda s: bool(LO_FORMAT.match(s)))
    if bad.any():
        raise AssertionError(
            f"{int(bad.sum())} learning_order strings are not of the form 0.<digits> without trailing zeros"
        )
    return sel


@dataclass
class FrameResult:
    frame: pd.DataFrame  # N rows, sorted, with rank/slice/stratum columns (texts kept)
    dedup: pd.DataFrame  # UF after dropping duplicated ids (61,113 rows)
    duplicated_ids: list[str]
    missing_from_selector: pd.DataFrame
    selector_not_in_uf: list[str]
    checks: dict


def build_frame(uf: pd.DataFrame, selector: pd.DataFrame, expected: dict | None = None) -> FrameResult:
    """Build the sorted frame; ``expected`` defaults to ``constants.yaml``'s ``frame`` block."""
    c = constants.load()["frame"] if expected is None else expected
    checks: dict = {}
    if len(uf) != c["n_rows_raw"]:
        raise AssertionError(f"expected {c['n_rows_raw']} UF rows, got {len(uf)}")

    vc = uf.prompt_id.value_counts()
    dup_ids = sorted(vc[vc > 1].index)
    n_dup_rows = int(uf.prompt_id.isin(dup_ids).sum())
    if len(dup_ids) != c["n_duplicated_ids"] or n_dup_rows != c["n_duplicated_rows"]:
        raise AssertionError(f"duplicates: {len(dup_ids)} ids / {n_dup_rows} rows")
    checks["max_rows_per_duplicated_id"] = int(vc.max())
    dedup = uf[~uf.prompt_id.isin(dup_ids)].copy()

    fr = dedup.merge(selector, on="prompt_id", how="inner", validate="one_to_one")
    if len(fr) != c["n_frame"]:
        raise AssertionError(f"expected N={c['n_frame']}, got {len(fr)}")
    missing = dedup[~dedup.prompt_id.isin(selector.prompt_id)]
    if len(missing) != c["n_missing_from_selector"]:
        raise AssertionError(f"missing from selector: {len(missing)}")
    checks["missing_all_lc_eq_lr"] = bool((missing.lc == missing.lr).all())
    checks["missing_all_identical_text"] = bool(missing.identical_text.all())
    checks["frame_identical_text_pairs"] = int(fr.identical_text.sum())
    sel_extra = sorted(set(selector.prompt_id) - set(dedup.prompt_id))
    checks["selector_ids_not_in_dedup_uf"] = len(sel_extra)
    checks["selector_extra_ids_are_duplicated_ids"] = set(sel_extra) <= set(dup_ids)

    # Stable sort by the exact string, then prompt_id; cross-check against exact decimal order.
    fr = fr.sort_values(["learning_order", "prompt_id"], kind="mergesort").reset_index(drop=True)
    dec = sorted(range(len(fr)), key=lambda i: (Decimal(fr.learning_order.iat[i]), fr.prompt_id.iat[i]))
    checks["string_order_equals_decimal_order"] = dec == list(range(len(fr)))
    if not checks["string_order_equals_decimal_order"]:
        raise AssertionError("string order differs from exact decimal order")
    flt = fr.learning_order.astype(float)
    checks["float_order_equals_string_order"] = bool(
        (fr.assign(_f=flt).sort_values(["_f", "prompt_id"], kind="mergesort").index == fr.index).all()
    )
    checks["n_learning_order_values_tied"] = int(fr.learning_order.duplicated(keep=False).sum())

    n = len(fr)
    e20, h20, h50 = c["e20"], c["h20"], c["h50"]
    if not (e20 == int(0.2 * n) and h50 == n // 2):
        raise AssertionError("slice sizes do not match floor(0.2N) / floor(0.5N)")
    fr["rank"] = np.arange(n)
    fr["slice"] = np.where(fr["rank"] < e20, "E20", np.where(fr["rank"] >= n - h20, "H20", "MID"))
    fr["in_h50"] = fr["rank"] >= n - h50
    fr["in_census"] = (fr["rank"] < e20) | fr["in_h50"]
    for name, b in {"E20_end": e20, "H20_start": n - h20, "H50_start": n - h50}.items():
        lo_prev, lo_next = fr.learning_order.iat[b - 1], fr.learning_order.iat[b]
        if lo_prev == lo_next:
            raise AssertionError(f"a learning_order tie spans the {name} boundary")
        checks[f"boundary_{name}"] = {"rank": int(b), "lo_before": lo_prev, "lo_after": lo_next}
    fr["tie"] = fr.score_chosen == fr.score_rejected
    fr["stratum"] = np.where(fr.slice == "MID", "MID", fr.slice + np.where(fr.tie, "_tie", "_nontie"))
    fr["gap"] = fr.score_chosen - fr.score_rejected

    counts = {s: int((fr.stratum == s).sum()) for s in c["strata_expected"]}
    if counts != c["strata_expected"]:
        raise AssertionError(f"strata {counts} != expected {c['strata_expected']}")
    checks["strata"] = counts
    checks["census_pairs"] = int(fr.in_census.sum())
    checks["h50_strata"] = {
        "H50_nontie": int((fr.in_h50 & ~fr.tie).sum()),
        "H50_tie": int((fr.in_h50 & fr.tie).sum()),
    }
    checks["mean_lc_plus_lr"] = {s: float((fr.lc + fr.lr)[fr.slice == s].mean()) for s in SLICES}
    return FrameResult(fr, dedup, dup_ids, missing, sel_extra, checks)


def c_empty(frame: pd.DataFrame) -> pd.DataFrame:
    """Frame pairs whose UF-chosen response is the empty string."""
    return frame[frame.chosen_text == ""]


def c_null_pool(dedup: pd.DataFrame) -> pd.DataFrame:
    """Non-empty identical-text pairs among the deduplicated UF rows."""
    return dedup[dedup.identical_text & (dedup.chosen_text != "")]


FRAME_COLUMNS = [
    "rank",
    "prompt_id",
    "uf_row",
    "learning_order",
    "slice",
    "in_h50",
    "in_census",
    "stratum",
    "tie",
    "score_chosen",
    "score_rejected",
    "lc",
    "lr",
]


def frame_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Text-free frame table for the run folder (floats written as Python repr strings)."""
    t = frame[FRAME_COLUMNS].copy()
    for col in ("score_chosen", "score_rejected"):
        t[col] = t[col].map(repr)
    return t
