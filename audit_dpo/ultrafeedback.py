"""UltraFeedback pairs ranked by Selective DPO's learning order, and the raw UltraFeedback source of each prompt."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import constants
from .hashing import JSON, file_sha256, git_blob_sha1

# With no trailing zero, string order and string equality match the numbers' order and equality.
LO_FORMAT = re.compile(r"^0\.\d*[1-9]$")
SLICES = ("E20", "H50")
RAW_PREFIX = "uf_raw_"  # names of the raw UltraFeedback files in constants.INPUTS
TASK_SOURCES = ("false_qa", "flan")


def verify_input(name: str) -> dict[str, str | bool | None]:
    """Return one input's record for a run manifest; raise AssertionError if its SHA-256 differs from the pin."""
    pin = constants.INPUTS[name]
    sha = file_sha256(constants.repo_path(pin["local"]))
    if sha != pin["sha256"]:
        raise AssertionError(f"{name}: sha256 {sha} != pin {pin['sha256']}")
    revision = pin.get("revision", pin.get("commit"))
    return {"repo": pin["repo"], "revision": revision, "path": pin["local"], "sha256": sha, "matches_pin": True}


def resolve_selector() -> dict[str, str | bool]:
    """Return the learning-order file's record (the pinned path, else the local copy) once its SHA-256 matches."""
    pin = constants.INPUTS["selector"]
    p = constants.repo_path(pin["local"])
    if p.exists():
        choice, path = "repo-pinned file (GitHub raw at the pinned commit)", p
    else:
        choice, path = "local fallback copy", constants.repo_path(pin["local_fallback"])
    sha = file_sha256(path)
    if sha != pin["sha256"]:
        raise AssertionError(f"selector sha256 {sha} != pin {pin['sha256']}")
    blob = git_blob_sha1(path)
    return {
        "choice": choice,
        "path": str(path.relative_to(constants.REPO_ROOT)),
        "sha256": sha,
        "git_blob_sha1": blob,
        "git_blob_sha1_matches_pinned_tree": blob == pin["git_blob_sha1"],
        "source": f"https://github.com/{pin['repo']}/blob/{pin['commit']}/{pin['file']}",
    }


def load_uf(path: str | Path) -> pd.DataFrame:
    """Return UF-binarized rows with byte-exact texts and their row index; each must be one turn on ``prompt``."""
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


def drop_duplicated_ids(
    uf: pd.DataFrame, c: constants.PairCounts, checks: dict[str, JSON]
) -> tuple[list[str], pd.DataFrame]:
    """Return the duplicated prompt_ids and UF-binarized without any of their rows, after checking the counts."""
    vc = uf.prompt_id.value_counts()
    dup_ids = sorted(vc[vc > 1].index)
    n_dup_rows = int(uf.prompt_id.isin(dup_ids).sum())
    if len(dup_ids) != c["n_duplicated_ids"] or n_dup_rows != c["n_duplicated_rows"]:
        raise AssertionError(f"duplicates: {len(dup_ids)} ids / {n_dup_rows} rows")
    checks["max_rows_per_duplicated_id"] = int(vc.max())
    return dup_ids, uf[~uf.prompt_id.isin(dup_ids)].copy()


def join_selector(
    dedup: pd.DataFrame, selector: pd.DataFrame, dup_ids: list[str], c: constants.PairCounts, checks: dict[str, JSON]
) -> pd.DataFrame:
    """Return UF-binarized joined with the selector, after checking the counts and why UF rows are missing."""
    pairs = dedup.merge(selector, on="prompt_id", how="inner", validate="one_to_one")
    if len(pairs) != c["n_pairs"]:
        raise AssertionError(f"expected N={c['n_pairs']}, got {len(pairs)}")
    missing = dedup[~dedup.prompt_id.isin(selector.prompt_id)]
    if len(missing) != c["n_missing_from_selector"]:
        raise AssertionError(f"missing from selector: {len(missing)}")
    # Selective DPO dropped identical-text pairs; these checks confirm that is why ids are missing.
    checks["missing_all_lc_eq_lr"] = bool((missing.lc == missing.lr).all())
    checks["missing_all_identical_text"] = bool(missing.identical_text.all())
    checks["identical_text_pairs"] = int(pairs.identical_text.sum())
    sel_extra = sorted(set(selector.prompt_id) - set(dedup.prompt_id))
    checks["selector_ids_not_in_dedup_uf"] = len(sel_extra)
    checks["selector_extra_ids_are_duplicated_ids"] = set(sel_extra) <= set(dup_ids)
    return pairs


def sort_by_learning_order(pairs: pd.DataFrame, checks: dict[str, JSON]) -> pd.DataFrame:
    """Return the pairs sorted by (learning_order, prompt_id), after checking the order against exact decimals."""
    # Sort the exact strings: parsing them as floats could tie or reorder close values.
    pairs = pairs.sort_values(["learning_order", "prompt_id"], kind="mergesort").reset_index(drop=True)
    dec = sorted(range(len(pairs)), key=lambda i: (Decimal(pairs.learning_order.iat[i]), pairs.prompt_id.iat[i]))
    checks["string_order_equals_decimal_order"] = dec == list(range(len(pairs)))
    if not checks["string_order_equals_decimal_order"]:
        raise AssertionError("string order differs from exact decimal order")
    flt = pairs.learning_order.astype(float)
    checks["float_order_equals_string_order"] = bool(
        (pairs.assign(_f=flt).sort_values(["_f", "prompt_id"], kind="mergesort").index == pairs.index).all()
    )
    checks["n_learning_order_values_tied"] = int(pairs.learning_order.duplicated(keep=False).sum())
    return pairs


def add_slices(pairs: pd.DataFrame, c: constants.PairCounts, checks: dict[str, JSON]) -> None:
    """Add the rank, in_h50, slice, tie and gap columns, checking the slice sizes and boundaries and the strata."""
    n = len(pairs)
    e20, h50 = c["e20"], c["h50"]
    if not (e20 == int(0.2 * n) and h50 == n // 2):
        raise AssertionError("slice sizes do not match floor(0.2N) / floor(0.5N)")
    pairs["rank"] = np.arange(n)
    # H50 is the half Selective DPO drops.
    pairs["in_h50"] = pairs["rank"] >= n - h50
    pairs["slice"] = np.where(pairs["rank"] < e20, "E20", np.where(pairs.in_h50, "H50", "MID"))
    for name, b in {"E20_end": e20, "H50_start": n - h50}.items():
        lo_prev, lo_next = pairs.learning_order.iat[b - 1], pairs.learning_order.iat[b]
        if lo_prev == lo_next:
            raise AssertionError(f"a learning_order tie spans the {name} boundary")
        checks[f"boundary_{name}"] = {"rank": int(b), "lo_before": lo_prev, "lo_after": lo_next}
    pairs["tie"] = pairs.score_chosen == pairs.score_rejected
    pairs["gap"] = pairs.score_chosen - pairs.score_rejected
    stratum = pairs.slice + np.where(pairs.tie, "_tie", "_nontie")
    counts = {s: int((stratum == s).sum()) for s in c["strata_expected"]}
    if counts != c["strata_expected"]:
        raise AssertionError(f"strata {counts} != expected {c['strata_expected']}")
    checks["strata"] = counts


def rank_pairs(
    uf: pd.DataFrame, selector: pd.DataFrame, expected: constants.PairCounts = constants.PAIR_COUNTS
) -> tuple[pd.DataFrame, dict[str, JSON]]:
    """Return the pairs sorted by (learning_order, prompt_id) and the checks; raise AssertionError if one fails."""
    selector = selector[["prompt_id", "learning_order"]].astype(str)
    if selector.prompt_id.duplicated().any():
        raise AssertionError("selector prompt_id not unique")
    bad = ~selector.learning_order.map(lambda s: bool(LO_FORMAT.match(s)))
    if bad.any():
        raise AssertionError(
            f"{int(bad.sum())} learning_order strings are not of the form 0.<digits> without trailing zeros"
        )
    if len(uf) != expected["n_rows_raw"]:
        raise AssertionError(f"expected {expected['n_rows_raw']} UF rows, got {len(uf)}")
    checks: dict[str, JSON] = {}
    dup_ids, dedup = drop_duplicated_ids(uf, expected, checks)
    pairs = sort_by_learning_order(join_selector(dedup, selector, dup_ids, expected, checks), checks)
    add_slices(pairs, expected, checks)
    checks["mean_lc_plus_lr"] = {s: float((pairs.lc + pairs.lr)[pairs.slice == s].mean()) for s in SLICES}
    return pairs, checks


def load_ranked_pairs() -> tuple[pd.DataFrame, dict[str, JSON]]:
    """Return the 60,679 pinned pairs, easiest first, and the input records and ranking checks for a manifest."""
    checks: dict[str, JSON] = {"inputs": {"uf_binarized": verify_input("uf_binarized")}, "selector": resolve_selector()}
    uf = load_uf(constants.repo_path(constants.INPUTS["uf_binarized"]["local"]))
    selector_path = constants.repo_path(checks["selector"]["path"])
    selector = pd.read_csv(selector_path, usecols=["prompt_id", "learning_order"], dtype=str, keep_default_na=False)
    pairs, checks["pair_checks"] = rank_pairs(uf, selector)
    return pairs, checks


def raw_paths() -> dict[str, Path]:
    """Return the pinned raw UltraFeedback files as ``{source: path}`` by file name; raise if one is missing."""
    pins = [pin for name, pin in constants.INPUTS.items() if name.startswith(RAW_PREFIX)]
    if not pins:
        raise FileNotFoundError(f"no '{RAW_PREFIX}*' inputs in audit_dpo/constants.py")
    paths = sorted((constants.repo_path(pin["local"]) for pin in pins), key=lambda p: p.name)
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} raw UltraFeedback file(s) missing; run `make data`: {missing}")
    return {p.stem: p for p in paths}


def sources(instructions: pd.Series, paths: dict[str, Path] | None = None) -> pd.Series:
    """Return the raw file (``paths``, else ``raw_paths()``) holding each exact instruction; raise if one has none."""
    # The first file by name wins; no ranked pair's instruction is in two files, nor in TruthfulQA [verified].
    source_of: dict[str, str] = {}
    for name, path in sorted((raw_paths() if paths is None else paths).items(), key=lambda item: item[1].name):
        with open(path, encoding="utf-8") as fh:  # explicit UTF-8, so the read never depends on the platform default
            for line in fh:
                source_of.setdefault(json.loads(line)["instruction"], name)
    out = instructions.map(source_of).rename("source")
    n_missing = int(out.isna().sum())
    if n_missing:
        raise ValueError(f"{n_missing} of {len(out)} instructions are in no raw UltraFeedback file")
    return out


def regime(source: pd.Series) -> pd.Series:
    """Return "task" for FLAN and FalseQA (short, objective answers), else "chat"; raise if a source is missing."""
    if source.isna().any():
        raise ValueError(f"{int(source.isna().sum())} of {len(source)} sources are missing")
    return pd.Series(np.where(source.isin(TASK_SOURCES), "task", "chat"), index=source.index, name="regime")
