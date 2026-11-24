"""UltraFeedback pairs ranked by Selective DPO's learning order, and the raw UltraFeedback source of each prompt."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet

from . import config

# With no trailing zero, string order and string equality match the numbers' order and equality.
LO_FORMAT = re.compile(r"^0\.\d*[1-9]$")
RAW_PREFIX = "uf_raw_"  # names of the raw UltraFeedback files in config.INPUTS
TASK_SOURCES = ("false_qa", "flan")


def verify_input(name: str) -> None:
    """Raise FileNotFoundError if a pinned input is missing."""
    path = config.input_path(name)
    if not path.exists():
        raise FileNotFoundError(f"{name}: {path} is missing; run `make data`")


def load_uf(path: str | Path) -> pd.DataFrame:
    """Return UF-binarized rows with byte-exact texts and their row index; each must be one turn on ``prompt``."""
    tb = pyarrow.parquet.read_table(
        path, columns=["prompt", "prompt_id", "chosen", "rejected", "score_chosen", "score_rejected"]
    )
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
    return df


def drop_duplicated_ids(uf: pd.DataFrame, c: config.PairCounts) -> pd.DataFrame:
    """Return UF-binarized without any row of a duplicated prompt_id, after checking the counts."""
    vc = uf.prompt_id.value_counts()
    dup_ids = vc[vc > 1].index
    n_dup_rows = int(uf.prompt_id.isin(dup_ids).sum())
    if len(dup_ids) != c["n_duplicated_ids"] or n_dup_rows != c["n_duplicated_rows"]:
        raise AssertionError(f"duplicates: {len(dup_ids)} ids / {n_dup_rows} rows")
    return uf[~uf.prompt_id.isin(dup_ids)].copy()


def join_selector(dedup: pd.DataFrame, selector: pd.DataFrame, c: config.PairCounts) -> pd.DataFrame:
    """Return UF-binarized joined with the selector, after checking the counts and why UF rows are missing."""
    pairs = dedup.merge(selector, on="prompt_id", how="inner", validate="one_to_one")
    if len(pairs) != c["n_pairs"]:
        raise AssertionError(f"expected N={c['n_pairs']}, got {len(pairs)}")
    missing = dedup[~dedup.prompt_id.isin(selector.prompt_id)]
    if len(missing) != c["n_missing_from_selector"]:
        raise AssertionError(f"missing from selector: {len(missing)}")
    # Selective DPO dropped the pairs whose two answers are identical, which is why these ids are missing.
    if not (missing.chosen_text == missing.rejected_text).all():
        raise AssertionError("a pair missing from the selector has two different answers")
    return pairs


def add_slices(pairs: pd.DataFrame, c: config.PairCounts) -> None:
    """Add the rank, in_h50, slice and tie columns, checking the slice sizes and boundaries and the strata."""
    n = len(pairs)
    e20, h50 = c["e20"], c["h50"]
    if not (e20 == int(0.2 * n) and h50 == n // 2):
        raise AssertionError("slice sizes do not match floor(0.2N) / floor(0.5N)")
    pairs["rank"] = np.arange(n)
    # H50 is the half Selective DPO drops.
    pairs["in_h50"] = pairs["rank"] >= n - h50
    pairs["slice"] = np.where(pairs["rank"] < e20, config.E20, np.where(pairs.in_h50, config.H50, config.MID))
    for name, b in {"E20_end": e20, "H50_start": n - h50}.items():
        if pairs.learning_order.iat[b - 1] == pairs.learning_order.iat[b]:
            raise AssertionError(f"a learning_order tie spans the {name} boundary")
    pairs["tie"] = pairs.score_chosen == pairs.score_rejected
    stratum = pairs.slice + np.where(pairs.tie, "_tie", "_nontie")
    counts = {s: int((stratum == s).sum()) for s in c["strata_expected"]}
    if counts != c["strata_expected"]:
        raise AssertionError(f"strata {counts} != expected {c['strata_expected']}")


def rank_pairs(
    uf: pd.DataFrame, selector: pd.DataFrame, expected: config.PairCounts = config.PAIR_COUNTS
) -> pd.DataFrame:
    """Return the pairs sorted by (learning_order, prompt_id), with their slices; raise AssertionError on a failure."""
    if selector.prompt_id.duplicated().any():
        raise AssertionError("selector prompt_id not unique")
    bad = ~selector.learning_order.map(lambda s: bool(LO_FORMAT.match(s)))
    if bad.any():
        raise AssertionError(
            f"{int(bad.sum())} learning_order strings are not of the form 0.<digits> without trailing zeros"
        )
    if len(uf) != expected["n_rows_raw"]:
        raise AssertionError(f"expected {expected['n_rows_raw']} UF rows, got {len(uf)}")
    pairs = join_selector(drop_duplicated_ids(uf, expected), selector, expected)
    # Sort the exact strings: parsing them as floats could tie or reorder close values.
    pairs = pairs.sort_values(["learning_order", "prompt_id"], kind="mergesort").reset_index(drop=True)
    add_slices(pairs, expected)
    return pairs


def load_ranked_pairs() -> pd.DataFrame:
    """Return the 60,679 pinned pairs, easiest first."""
    for name in ("uf_binarized", "selector"):
        verify_input(name)
    uf = load_uf(config.input_path("uf_binarized"))
    selector = pd.read_csv(
        config.input_path("selector"), usecols=["prompt_id", "learning_order"], dtype=str, keep_default_na=False
    )
    return rank_pairs(uf, selector)


def raw_paths() -> dict[str, Path]:
    """Return the pinned raw UltraFeedback files as ``{source: path}`` by file name; raise if one is missing."""
    names = [name for name in config.INPUTS if name.startswith(RAW_PREFIX)]
    paths = sorted((config.input_path(name) for name in names), key=lambda p: p.name)
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} raw UltraFeedback file(s) missing; run `make data`: {missing}")
    return {p.stem: p for p in paths}


def sources(instructions: pd.Series, paths: dict[str, Path] | None = None) -> pd.Series:
    """Return the raw file (``paths``, else ``raw_paths()``) holding each exact instruction; raise if one has none."""
    # The first file by name wins; no ranked pair's instruction is in two files, nor in TruthfulQA [verified].
    source_of: dict[str, str] = {}
    for name, path in sorted((raw_paths() if paths is None else paths).items(), key=lambda item: item[1].name):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                source_of.setdefault(json.loads(line)["instruction"], name)
    out = instructions.map(source_of).rename("source")
    n_missing = int(out.isna().sum())
    if n_missing:
        raise ValueError(f"{n_missing} of {len(out)} instructions are in no raw UltraFeedback file")
    return out


def regime(source: pd.Series) -> pd.Series:
    """Return "task" for FLAN and FalseQA (short, objective answers), else "chat"."""
    return pd.Series(np.where(source.isin(TASK_SOURCES), "task", "chat"), index=source.index, name="regime")
