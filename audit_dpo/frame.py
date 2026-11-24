"""Build the UltraFeedback frame: UF-binarized joined with Selective DPO's learning order, sorted by difficulty."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import constants
from .hashspec import JSON

# With no trailing zero, string order and string equality match the numbers' order and equality.
LO_FORMAT = re.compile(r"^0\.\d*[1-9]$")
SLICES = ("E20", "H50")


def load_uf(path: str | Path) -> pd.DataFrame:
    """Load UF-binarized rows with byte-exact texts; ``uf_row`` is the row index in the source file.

    Raises:
        AssertionError: If a row is not one (user, assistant) turn whose user text equals ``prompt``.
    """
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
    """Load a selector CSV's prompt_id and exact learning_order strings (no float parsing)."""
    return load_selector_df(
        pd.read_csv(path, usecols=["prompt_id", "learning_order"], dtype=str, keep_default_na=False)
    )


def load_selector_df(sel: pd.DataFrame) -> pd.DataFrame:
    """Return a selector table's prompt_id and learning_order columns as validated strings.

    Raises:
        AssertionError: If a prompt_id repeats or a learning_order is not ``0.<digits>`` without trailing zeros.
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


class FrameCounts(TypedDict):
    """Expected counts, as in the ``frame`` block of ``constants.yaml``."""

    n_rows_raw: int
    n_duplicated_ids: int
    n_duplicated_rows: int
    n_frame: int
    n_missing_from_selector: int
    e20: int
    h50: int
    strata_expected: dict[str, int]


@dataclass
class FrameResult:
    """The sorted frame, the tables it was built from and the checks made on the way.

    Attributes:
        frame: The N frame rows, sorted, with rank, slice and tie columns and the texts.
        dedup: UF-binarized without the duplicated prompt_ids.
        checks: Check results for a run manifest.
    """

    frame: pd.DataFrame
    dedup: pd.DataFrame
    duplicated_ids: list[str]
    missing_from_selector: pd.DataFrame
    selector_not_in_uf: list[str]
    checks: dict[str, JSON]


def drop_duplicated_ids(uf: pd.DataFrame, c: FrameCounts, checks: dict[str, JSON]) -> tuple[list[str], pd.DataFrame]:
    """Return the duplicated prompt_ids and UF-binarized without any of their rows, after checking the counts."""
    vc = uf.prompt_id.value_counts()
    dup_ids = sorted(vc[vc > 1].index)
    n_dup_rows = int(uf.prompt_id.isin(dup_ids).sum())
    if len(dup_ids) != c["n_duplicated_ids"] or n_dup_rows != c["n_duplicated_rows"]:
        raise AssertionError(f"duplicates: {len(dup_ids)} ids / {n_dup_rows} rows")
    checks["max_rows_per_duplicated_id"] = int(vc.max())
    return dup_ids, uf[~uf.prompt_id.isin(dup_ids)].copy()


def join_selector(
    dedup: pd.DataFrame, selector: pd.DataFrame, dup_ids: list[str], c: FrameCounts, checks: dict[str, JSON]
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Return the join with the selector, the UF rows it lacks and the selector ids UF lacks, after the count checks."""
    fr = dedup.merge(selector, on="prompt_id", how="inner", validate="one_to_one")
    if len(fr) != c["n_frame"]:
        raise AssertionError(f"expected N={c['n_frame']}, got {len(fr)}")
    missing = dedup[~dedup.prompt_id.isin(selector.prompt_id)]
    if len(missing) != c["n_missing_from_selector"]:
        raise AssertionError(f"missing from selector: {len(missing)}")
    # Selective DPO dropped identical-text pairs; these checks confirm that is why ids are missing.
    checks["missing_all_lc_eq_lr"] = bool((missing.lc == missing.lr).all())
    checks["missing_all_identical_text"] = bool(missing.identical_text.all())
    checks["frame_identical_text_pairs"] = int(fr.identical_text.sum())
    sel_extra = sorted(set(selector.prompt_id) - set(dedup.prompt_id))
    checks["selector_ids_not_in_dedup_uf"] = len(sel_extra)
    checks["selector_extra_ids_are_duplicated_ids"] = set(sel_extra) <= set(dup_ids)
    return fr, missing, sel_extra


def sort_by_learning_order(fr: pd.DataFrame, checks: dict[str, JSON]) -> pd.DataFrame:
    """Return the frame sorted by (learning_order, prompt_id), after checking the order against exact decimals."""
    # Sort the exact strings: parsing them as floats could tie or reorder close values.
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
    return fr


def add_slices(fr: pd.DataFrame, c: FrameCounts, checks: dict[str, JSON]) -> None:
    """Add the rank, in_h50, slice, tie and gap columns, checking the slice sizes and boundaries and the strata."""
    n = len(fr)
    e20, h50 = c["e20"], c["h50"]
    if not (e20 == int(0.2 * n) and h50 == n // 2):
        raise AssertionError("slice sizes do not match floor(0.2N) / floor(0.5N)")
    fr["rank"] = np.arange(n)
    # H50 is the half Selective DPO drops.
    fr["in_h50"] = fr["rank"] >= n - h50
    fr["slice"] = np.where(fr["rank"] < e20, "E20", np.where(fr.in_h50, "H50", "MID"))
    for name, b in {"E20_end": e20, "H50_start": n - h50}.items():
        lo_prev, lo_next = fr.learning_order.iat[b - 1], fr.learning_order.iat[b]
        if lo_prev == lo_next:
            raise AssertionError(f"a learning_order tie spans the {name} boundary")
        checks[f"boundary_{name}"] = {"rank": int(b), "lo_before": lo_prev, "lo_after": lo_next}
    fr["tie"] = fr.score_chosen == fr.score_rejected
    fr["gap"] = fr.score_chosen - fr.score_rejected
    stratum = fr.slice + np.where(fr.tie, "_tie", "_nontie")
    counts = {s: int((stratum == s).sum()) for s in c["strata_expected"]}
    if counts != c["strata_expected"]:
        raise AssertionError(f"strata {counts} != expected {c['strata_expected']}")
    checks["strata"] = counts


def build_frame(uf: pd.DataFrame, selector: pd.DataFrame, expected: FrameCounts | None = None) -> FrameResult:
    """Build the sorted frame and check it against ``expected``, by default the ``frame`` block of ``constants.yaml``.

    Raises:
        AssertionError: If a count, the sort order or a slice boundary fails its check.
    """
    c = constants.load()["frame"] if expected is None else expected
    checks: dict[str, JSON] = {}
    if len(uf) != c["n_rows_raw"]:
        raise AssertionError(f"expected {c['n_rows_raw']} UF rows, got {len(uf)}")
    dup_ids, dedup = drop_duplicated_ids(uf, c, checks)
    fr, missing, sel_extra = join_selector(dedup, selector, dup_ids, c, checks)
    fr = sort_by_learning_order(fr, checks)
    add_slices(fr, c, checks)
    checks["mean_lc_plus_lr"] = {s: float((fr.lc + fr.lr)[fr.slice == s].mean()) for s in SLICES}
    return FrameResult(fr, dedup, dup_ids, missing, sel_extra, checks)
