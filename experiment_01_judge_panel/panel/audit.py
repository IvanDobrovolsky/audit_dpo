"""Author audit: draw the pairs, write the blinded sheets and score the authors' labels."""

from __future__ import annotations

import csv
import io
from collections import Counter
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
import pandas as pd

from audit_dpo import sampling

from . import agreement, prompts
from .agreement import AgreementSummary, BootstrapInterval, ChanceCorrected, Proportion
from .build import DROPPED, Texts
from .score import CODING_VALUE, CONFIRMED, REVERSED, X, count_codes, order_consistent, verdict_columns

# Draw order: each part skips pairs drawn before it, so random_h50 stays a plain sample of all of H50.
PARTS = ("random_h50", "reversed", "confirmed_h50", "anchor")
SHEET_COLUMNS = ["id", "instruction", "response_A", "response_B", "question", "label"]
KEY_COLUMNS = ["id", "item_key", "prompt_id", "part", "panel_status", "flip", "tie", "lc", "lr"]
LABELS = ("A", "B")


class AuditConfig(TypedDict):
    """The ``judge_panel.audit`` config block."""

    authors: list[str]
    n_pairs: int
    n_random_h50: int
    n_reversed: int
    n_confirmed_h50: int
    bootstrap_replicates: int
    purposes: dict[str, str]


class RaterAgreement(AgreementSummary):
    """Agreement within one group of raters, with pair-level bootstrap intervals."""

    coding: str
    bootstrap_95: dict[str, BootstrapInterval]
    pairwise: NotRequired[dict[str, Proportion]]


class JudgeComparison(TypedDict):
    """The author majority against one judge's order-consistent verdicts."""

    agreement: Proportion
    cohen_kappa: ChanceCorrected


class PartScore(TypedDict):
    """Scores on one audit part."""

    pairs: int
    agrees_with_panel: Proportion
    length_rule_agrees_with_majority: Proportion
    panel_class_by_majority: dict[str, dict[str, int]]


class PrecisionSet(TypedDict):
    """Length checks on the flip-list pairs that have an author majority."""

    length_rule_agrees_with_majority: Proportion
    rejected_longer: Proportion
    ties: int


class AuditScore(TypedDict):
    """Scores of the author audit."""

    coding: str
    labels_per_author: dict[str, int]
    agreement: dict[str, RaterAgreement]
    majority_vs_judge: dict[str, JudgeComparison]
    majority_decided: int
    precision_panel_reversed: Proportion  # flip-list pairs whose author majority prefers UF-rejected
    precision_set: PrecisionSet
    per_part: dict[str, PartScore]
    random_h50_prefers_rejected: dict[str, Proportion]
    length_rule_agrees_with_majority: Proportion


def sheet_name(author: str) -> str:
    """Return the file name of one author's sheet."""
    return f"sheet_{author}.csv"


def draw(pairs: pd.DataFrame, cfg: AuditConfig, comparison: str, salt: str, judge_ids: Sequence[str]) -> pd.DataFrame:
    """Draw the audit pairs from the census pair table and return the key, sorted by sheet id.

    Args:
        pairs: Census pair table from ``score.pair_table``, with the ``flip`` flag.
        cfg: The audit config.
        comparison: Comparison slice the anchor pairs come from.
        salt: Secret salt, so that sheet ids and A/B orders cannot be recomputed from the public seed.
        judge_ids: Judges whose census verdicts are copied into the key.

    Returns:
        ``KEY_COLUMNS``, the census verdict columns and each author's A/B slot of the UF-chosen response.

    Raises:
        ValueError: If the part sizes exceed ``n_pairs``, a pool is too small, or two sheet ids collide.
    """
    purposes = cfg["purposes"]
    wanted = {
        "random_h50": int(cfg["n_random_h50"]),
        "reversed": int(cfg["n_reversed"]),
        "confirmed_h50": int(cfg["n_confirmed_h50"]),
    }
    wanted["anchor"] = int(cfg["n_pairs"]) - sum(wanted.values())
    if wanted["anchor"] < 0:
        raise ValueError("n_random_h50 + n_reversed + n_confirmed_h50 is larger than n_pairs")
    tie = pairs.tie.astype(bool)
    pools = {
        "random_h50": pairs.item_key[pairs.part == DROPPED],
        "reversed": pairs.item_key[pairs.flip.astype(bool)],
        "confirmed_h50": pairs.item_key[(pairs.part == DROPPED) & (pairs.status == CONFIRMED)],
        "anchor": pairs.item_key[(pairs.part == comparison) & ~tie & (pairs.status == CONFIRMED)],
    }
    taken: list[str] = []
    part_of: dict[str, str] = {}
    for part in PARTS:
        try:
            d = sampling.draw(pools[part].tolist(), purposes[part], wanted[part], excluded=set(taken))
        except ValueError:
            # Names no part and no count, because an author may read this message.
            raise ValueError(
                "an audit pool is too small; someone who is not labelling should check the counts"
            ) from None
        taken += d.primary
        part_of.update(dict.fromkeys(d.primary, part))
    rows = pairs.set_index("item_key").loc[taken].reset_index()
    key = pd.DataFrame(
        {
            "id": [sampling.h(purposes["id"], f"{salt}|{k}")[:12] for k in rows.item_key],
            "item_key": rows.item_key,
            "prompt_id": rows.prompt_id,
            "part": rows.item_key.map(part_of),
            "panel_status": rows.status,
            "flip": rows.flip.astype(bool),
            "tie": rows.tie.astype(bool),
            "lc": rows.lc.astype(int),
            "lr": rows.lr.astype(int),
            **{c: rows[c] for c in verdict_columns(judge_ids)},
        }
    )
    if key.id.duplicated().any():
        raise ValueError("opaque id collision; draw again with a new audit id")
    for author in cfg["authors"]:
        slot = [sampling.pick_index(purposes["order"], f"{salt}|{author}|{k}", 2) for k in key.item_key]
        key[f"chosen_slot_{author}"] = np.where(np.array(slot) == 0, "A", "B")
    return key.sort_values("id").reset_index(drop=True)


def sheet_csv(key: pd.DataFrame, author: str, texts: Texts, template: str) -> str:
    """Return one author's blinded sheet as CSV text, with the responses in that author's A/B order."""
    _, question = prompts.question_parts(template)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(SHEET_COLUMNS)
    for r in key.itertuples(index=False):
        instruction, chosen, rejected = texts[r.item_key]
        a, b = (chosen, rejected) if getattr(r, f"chosen_slot_{author}") == "A" else (rejected, chosen)
        w.writerow([r.id, instruction, a, b, question, ""])
    return buf.getvalue()


def instructions_text(template: str, authors: Sequence[str]) -> str:
    """Return the labelling instructions, quoting the judges' prompt verbatim with the pair's places in brackets."""
    shown = prompts.render(
        template, {"INSTRUCTION": "[instruction]", "RESPONSE_A": "[response A]", "RESPONSE_B": "[response B]"}
    )
    return (
        "Author audit: labelling instructions\n\n"
        "Label before you look at any judge-panel result. Do not open the key/ folder.\n"
        "Work alone: do not discuss pairs with the other authors until all three sheets are done.\n"
        "Do not use AI tools while labelling.\n\n"
        "Each row of your sheet is one user instruction and two responses, A and B. Each judge was sent only this\n"
        "text, with the row's instruction and responses in place of the bracketed words:\n\n"
        f"---\n{shown}\n---\n\n"
        "The question column of your sheet holds the same question.\n"
        "Write A or B in the label column of every row. You must choose one; there is no tie or skip.\n"
        "Change nothing else in the file. Open it so that cells stay plain text (for example Google Sheets:\n"
        "File > Import, with 'Convert text to numbers, dates, and formulas' unticked): a few texts start with = or -.\n"
        "Sheets: " + ", ".join(sheet_name(a) for a in authors) + "\n"
    )


def read_labels(path: Path, ids: Sequence[str], allow_blank: bool = False) -> dict[str, str | None]:
    """Return an author's labels by sheet id: ``A``, ``B``, or None for a blank when ``allow_blank``.

    Raises:
        ValueError: On missing, extra or repeated ids, a label other than A or B, or a blank unless ``allow_blank``.
    """
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    repeated = sorted(i for i, n in Counter(r["id"] for r in rows).items() if n > 1)
    if repeated:
        raise ValueError(f"{path.name}: ids appear more than once: {repeated[:10]}")
    got = {r["id"]: (r.get("label") or "").strip().upper() for r in rows}
    if set(got) != set(ids):
        raise ValueError(f"{path.name}: sheet ids differ from the key")
    bad = sorted(i for i, v in got.items() if v not in ("", *LABELS))
    if bad:
        raise ValueError(f"{path.name}: labels must be A or B; bad ids: {bad[:10]}")
    blank = sorted(i for i, v in got.items() if v == "")
    if blank and not allow_blank:
        raise ValueError(f"{path.name}: {len(blank)} rows have no label (the choice is forced); ids: {blank[:10]}")
    return {i: (v or None) for i, v in got.items()}


def code_labels(key: pd.DataFrame, labels: dict[str, dict[str, str | None]]) -> pd.DataFrame:
    """Return C (prefers UF-chosen), R (prefers UF-rejected) or None per pair and author."""
    out = pd.DataFrame({"id": key.id})
    for author, lab in labels.items():
        slot = key[f"chosen_slot_{author}"].tolist()
        letters = [lab[i] for i in key.id]  # not Series.map, which would turn a blank (None) into NaN
        coded = [None if x is None else ("C" if x == s else "R") for x, s in zip(letters, slot, strict=True)]
        out[author] = pd.Series(coded, index=out.index, dtype=object)
    return out


def majority(codes: pd.DataFrame, authors: Sequence[str]) -> pd.Series:
    """Return the author-majority code per pair: C or R when it has more votes than the other, else None."""
    c = (codes[list(authors)] == "C").sum(axis=1)
    r = (codes[list(authors)] == "R").sum(axis=1)
    return pd.Series(
        ["C" if x > y else "R" if y > x else None for x, y in zip(c, r, strict=True)], index=codes.index, dtype=object
    )


def _agreement(raters: np.ndarray, coding: str, n_boot: int, seed: int) -> RaterAgreement:
    counts = count_codes(raters)
    return {
        "coding": coding,
        **agreement.agreement_summary(counts),
        "bootstrap_95": agreement.bootstrap_summary(counts, n_boot, seed),
    }


def _length_rule(k: pd.DataFrame) -> Proportion:
    """Return the share of decided, unequal-length pairs where the author majority picked the longer response."""
    u = k[(k.lc != k.lr) & k.majority.notna()]
    longer = np.where(u.lc > u.lr, "C", "R")
    return agreement.wilson(int((u.majority.to_numpy() == longer).sum()), len(u))


def score(
    key: pd.DataFrame,
    codes: pd.DataFrame,
    authors: Sequence[str],
    judge_ids: Sequence[str],
    n_boot: int = 2000,
    seed: int = 0,
) -> AuditScore:
    """Return agreement among the authors and with the judges, and the author majority against the panel."""
    m = majority(codes, authors)
    k = key.assign(majority=m.to_numpy())
    a_codes = codes[list(authors)].fillna(X).to_numpy()
    consistent = np.stack([order_consistent(key, j) for j in judge_ids], axis=1)
    runs = key[verdict_columns(judge_ids)].to_numpy()
    base = f"{CODING_VALUE}; unit = one audit pair; raters = the {len(authors)} authors"
    groups = {
        "authors": (a_codes, f"{base} (each in their own A/B order); a blank is missing"),
        "authors_and_judges": (
            np.concatenate([a_codes, consistent], axis=1),
            f"{base} and the {len(judge_ids)} judges; a judge's value is its verdict when its two census orders "
            "agree, else missing",
        ),
        "authors_and_judge_runs": (
            np.concatenate([a_codes, runs], axis=1),
            f"{base} and the {runs.shape[1]} judge x order census runs; an invalid verdict is missing",
        ),
    }
    agree = {g: _agreement(r, c, n_boot, seed + i) for i, (g, (r, c)) in enumerate(groups.items())}
    pairwise = {}
    for a, b in combinations(authors, 2):
        ok = codes[a].notna() & codes[b].notna()
        pairwise[f"{a}~{b}"] = agreement.wilson(int((ok & (codes[a] == codes[b])).sum()), int(ok.sum()))
    agree["authors"]["pairwise"] = pairwise
    majority_vs_judge = {}
    for i, j in enumerate(judge_ids):
        v, mj = consistent[:, i], k.majority.to_numpy()
        ok = (v != X) & pd.notna(mj)
        majority_vs_judge[j] = {
            "agreement": agreement.wilson(int((ok & (v == mj)).sum()), int(ok.sum())),
            "cohen_kappa": agreement.cohen_kappa(list(mj), list(v), ["C", "R"]),
        }
    flips = k.flip.astype(bool)
    decided = k.majority.notna()
    precision_set = k[flips & decided]
    per_part = {}
    for part in PARTS:
        p = k[k.part == part]
        directed = p[p.panel_status.isin([REVERSED, CONFIRMED]) & p.majority.notna()]
        expected = np.where(directed.panel_status == REVERSED, "R", "C")
        per_part[part] = {
            "pairs": len(p),
            "agrees_with_panel": agreement.wilson(int((directed.majority.to_numpy() == expected).sum()), len(directed)),
            "length_rule_agrees_with_majority": _length_rule(p),
            "panel_class_by_majority": {
                str(cls): {str(mj): int(n) for mj, n in g.majority.fillna("none").value_counts().items()}
                for cls, g in p.groupby("panel_status")
            },
        }
    rand = k[k.part == "random_h50"]
    rand_nontie = rand[~rand.tie.astype(bool)]
    return {
        "coding": f"{CODING_VALUE}, using each author's own A/B order; a blank label is missing",
        "labels_per_author": {a: int(codes[a].notna().sum()) for a in authors},
        "agreement": agree,
        "majority_vs_judge": majority_vs_judge,
        "majority_decided": int(decided.sum()),
        "precision_panel_reversed": agreement.wilson(int((precision_set.majority == "R").sum()), len(precision_set)),
        "precision_set": {
            "length_rule_agrees_with_majority": _length_rule(precision_set),
            "rejected_longer": agreement.wilson(int((precision_set.lr > precision_set.lc).sum()), len(precision_set)),
            "ties": int(precision_set.tie.astype(bool).sum()),
        },
        "per_part": per_part,
        "random_h50_prefers_rejected": {
            "nontie": agreement.wilson(
                int((rand_nontie.majority == "R").sum()), int(rand_nontie.majority.notna().sum())
            ),
            "incl_ties": agreement.wilson(int((rand.majority == "R").sum()), int(rand.majority.notna().sum())),
        },
        "length_rule_agrees_with_majority": _length_rule(k),
    }
