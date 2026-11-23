"""Calibration battery inputs (protocol v1.2 §2.4): RewardBench 2 (RB2), HelpSteer3-slight and TIE.

RB2
- Eligible: the Focus, Math, Precise IF and Factuality subsets (1 correct + 3 incorrect each), minus
  the rows whose prompt text occurs more than once in RB2 (2 rows, one prompt) -> 1,311 rows.
- Key ``rb2:<subset>:<id>`` (ids repeat across subsets). The shown incorrect response is
  ``rejected[int(h('rb2-rej', key), 16) mod 3]``; the reference is ``chosen[0]``.
- ``models`` lists the generator of ``chosen + rejected`` in that order; each shown response gets a
  family tag (``families.py``). Nothing is excluded on family.
- Ties: the 51 rows whose id starts with ``tied:`` (each has >= 2 correct answers). Two correct
  answers are shown, ranked by ``h('tie-rb2-pick', f'{key}|{j}')`` over their indices j.

HelpSteer3 (preference train)
- Population: domain ``general``, language ``english``, single-turn (context = one user message).
- Key ``hs3:<sha256 of canonical {context, response1, response2}>`` (hash spec v1 canonical JSON).
- Sign convention (HS3 README): overall_preference -3 = "Response 1 is much better than Response 2",
  so a negative score prefers response1.
- Slight: |overall_preference| = 1 and every individual score has that same non-zero sign; the
  reference is the human-preferred response.
- TIE: every individual score is 0; response1 is put in slot A of order o1 (arbitrary, fixed).
  [verified 2026-10-04] No HS3 train row has an individual score of 0 (the 113,674 individual scores
  are all in {-3,-2,-1,1,2,3}), so this pool is EMPTY. ``tie_split`` is the flagged substitute used
  by the dry run until the team decides: overall_preference = 0 with every individual score in {-1, +1}
  and both signs present (annotators split between "slightly better" verdicts).
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import constants
from .families import family_of, own_family_flags, split_model
from .hashspec import canonical_bytes
from .sampling import h, pick_index, ranked

ELIGIBLE_SUBSETS = ("Focus", "Math", "Precise IF", "Factuality")


# ------------------------------------------------------------------------------------------ RB2
def load_rb2(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    for col in ("chosen", "rejected", "models"):
        df[col] = df[col].map(list)
    df["key"] = "rb2:" + df.subset + ":" + df.id
    if df.key.duplicated().any():
        raise AssertionError("rb2 keys not unique")
    return df


@dataclass
class Rb2Eligible:
    rows: pd.DataFrame
    dropped_shared_prompt: pd.DataFrame


def rb2_eligible(rb2: pd.DataFrame) -> Rb2Eligible:
    vc = rb2.prompt.value_counts()
    shared = set(vc[vc > 1].index)
    el = rb2[rb2.subset.isin(ELIGIBLE_SUBSETS)]
    dropped = el[el.prompt.isin(shared)]
    keep = el[~el.prompt.isin(shared)].copy()
    bad = keep[(keep.chosen.map(len) != 1) | (keep.rejected.map(len) != 3)]
    if len(bad):
        raise AssertionError("eligible RB2 rows must have 1 chosen and 3 rejected")
    if not (keep.models.map(len) == 4).all():
        raise AssertionError("eligible RB2 rows must list 4 models (chosen + rejected)")
    n_exp = constants.load()["sample"]["rb2_eligible_expected"]
    if len(keep) != n_exp:
        raise AssertionError(f"expected {n_exp} eligible RB2 rows, got {len(keep)}")
    return Rb2Eligible(keep, dropped)


def rb2_pair(row) -> dict:
    """The shown pair for one eligible RB2 row (reference = the correct response)."""
    p = constants.load()["purposes"]
    j = pick_index(p["rb2_rejected"], row.key, 3)
    m_ref, m_oth = row.models[0], row.models[1 + j]
    fam = [family_of(m_ref), family_of(m_oth)]
    return {
        "item_key": row.key,
        "source_id": row.id,
        "subset": row.subset,
        "instruction": row.prompt,
        "reference": row.chosen[0],
        "other": row.rejected[j],
        "rejected_index": j,
        "model_ref": split_model(m_ref)[0],
        "model_other": split_model(m_oth)[0],
        "human_edited_ref": split_model(m_ref)[1],
        "human_edited_other": split_model(m_oth)[1],
        "family_ref": fam[0],
        "family_other": fam[1],
        **own_family_flags(fam),
    }


def rb2_ties_rows(rb2: pd.DataFrame) -> pd.DataFrame:
    t = rb2[(rb2.subset == "Ties") & rb2.id.str.startswith("tied:")].copy()
    n_exp = constants.load()["sample"]["rb2_ties_rows_expected"]
    if len(t) != n_exp or not (t.chosen.map(len) >= 2).all():
        raise AssertionError("expected 51 'tied:' rows with >= 2 correct answers each")
    return t


def rb2_tie_pair(row) -> dict:
    """Two distinct correct answers of one RB2 Ties row, picked by hash rank."""
    p = constants.load()["purposes"]["tie_rb2_pick"]
    idx = ranked([f"{row.key}|{j}" for j in range(len(row.chosen))], p)
    picked: list[int] = []
    for k in idx:
        j = int(k.rsplit("|", 1)[1])
        if all(row.chosen[j] != row.chosen[i] for i in picked):
            picked.append(j)
        if len(picked) == 2:
            break
    if len(picked) < 2:
        raise AssertionError(f"{row.key}: fewer than two distinct correct answers")
    fam = family_of(row.models[0]) if len(row.models) == 1 else "mixed"
    return {
        "item_key": row.key,
        "source_id": row.id,
        "subset": row.subset,
        "instruction": row.prompt,
        "reference": row.chosen[picked[0]],
        "other": row.chosen[picked[1]],
        "picked_indices": f"{picked[0]},{picked[1]}",
        "family_ref": fam,
        "family_other": fam,
        **own_family_flags([fam]),
    }


# ------------------------------------------------------------------------------------------ HS3
def hs3_key(context: list, response1: str, response2: str) -> str:
    blob = canonical_bytes({"context": context, "response1": response1, "response2": response2})
    return "hs3:" + hashlib.sha256(blob).hexdigest()


def load_hs3(path: str | Path) -> pd.DataFrame:
    recs = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            recs.append(
                {
                    "hs3_row": i,
                    "domain": r["domain"],
                    "language": r["language"],
                    "context": r["context"],
                    "response1": r["response1"],
                    "response2": r["response2"],
                    "overall_preference": r["overall_preference"],
                    "individual_scores": [ip["score"] for ip in r["individual_preference"]],
                    "key": hs3_key(r["context"], r["response1"], r["response2"]),
                }
            )
    return pd.DataFrame.from_records(recs)


def _sign(x: int) -> int:
    return (x > 0) - (x < 0)


@dataclass
class Hs3Pools:
    population: pd.DataFrame
    slight: pd.DataFrame
    tie: pd.DataFrame  # protocol rule: every individual score is 0
    tie_split: pd.DataFrame  # substitute: overall 0, individual scores all +-1 with both signs
    duplicate_rows_dropped: int  # later copies of an exact duplicate (labels agree)
    conflicting_label_rows_dropped: int  # rows in duplicate groups whose labels disagree


def hs3_pools(hs3: pd.DataFrame) -> Hs3Pools:
    single = hs3.context.map(lambda c: len(c) == 1 and c[0]["role"] == "user")
    pop = hs3[(hs3.domain == "general") & (hs3.language == "english") & single].copy()
    # Exact duplicates (same context and responses) are common in HS3 train. Keep the first row of a
    # group whose labels all agree; drop every row of a group whose labels conflict.
    lab = pop.overall_preference.astype(str) + "|" + pop.individual_scores.map(lambda s: ",".join(map(str, s)))
    n_labels = lab.groupby(pop.key).transform("nunique")
    conflicting = int((n_labels > 1).sum())
    dup = int(pop.key.duplicated(keep="first").sum())
    pop = pop[(n_labels == 1) & ~pop.key.duplicated(keep="first")].copy()
    pop["instruction"] = pop.context.map(lambda c: c[0]["content"])
    ov = pop.overall_preference
    same_sign = pd.Series(
        [
            len(sc) > 0 and all(_sign(x) == _sign(o) for x in sc)
            for sc, o in zip(pop.individual_scores, ov, strict=True)
        ],
        index=pop.index,
        dtype=bool,
    )
    slight_mask = ov.abs().eq(1) & same_sign
    tie_mask = pd.Series(
        [len(sc) > 0 and all(x == 0 for x in sc) for sc in pop.individual_scores], index=pop.index, dtype=bool
    )
    split_mask = ov.eq(0) & pd.Series(
        [len(sc) > 0 and all(abs(x) == 1 for x in sc) and (1 in sc) and (-1 in sc) for sc in pop.individual_scores],
        index=pop.index,
        dtype=bool,
    )
    slight = pop[slight_mask].copy()
    tie = pop[tie_mask].copy()
    if not (tie.overall_preference == 0).all():
        raise AssertionError("an all-zero individual preference row has a non-zero overall preference")
    return Hs3Pools(pop, slight, tie, pop[split_mask].copy(), dup, conflicting)


def hs3_slight_pair(row) -> dict:
    ref_is_1 = row.overall_preference < 0
    return {
        "item_key": row.key,
        "source_id": str(row.hs3_row),
        "instruction": row.instruction,
        "reference": row.response1 if ref_is_1 else row.response2,
        "other": row.response2 if ref_is_1 else row.response1,
        "reference_slot_in_source": "response1" if ref_is_1 else "response2",
        "overall_preference": int(row.overall_preference),
        "individual_scores": ",".join(str(s) for s in row.individual_scores),
    }


def hs3_tie_pair(row) -> dict:
    return {
        "item_key": row.key,
        "source_id": str(row.hs3_row),
        "instruction": row.instruction,
        "reference": row.response1,
        "other": row.response2,
        "reference_slot_in_source": "response1",
        "overall_preference": int(row.overall_preference),
        "individual_scores": ",".join(str(s) for s in row.individual_scores),
    }


def hash_rank(purpose: str, key: str) -> str:
    return h(purpose, key)
