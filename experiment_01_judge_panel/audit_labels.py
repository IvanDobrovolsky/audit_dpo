"""The blinding gate: the audit was drawn from this census, its key is unchanged and every author labelled every pair."""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from audit_dpo.hashspec import JSON, file_sha256

LABELS = ("A", "B")


@dataclass(frozen=True)
class LabelledAudit:
    """An audit that passed the gate: its manifest, its key and each author's label by sheet id."""

    manifest: dict[str, JSON]
    key: pd.DataFrame
    labels: dict[str, dict[str, str]]


def read_audit_manifest(audit_dir: Path) -> dict[str, JSON]:
    """Return the audit manifest.

    Raises:
        ValueError: If the audit has not been drawn.
    """
    path = audit_dir / "manifest.json"
    if not path.exists():
        raise ValueError(f"the audit labels are not back yet: {path} not found, so draw the audit first")
    m = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(m, dict) or m.get("kind") != "audit":
        raise ValueError(f"{path} is not an audit manifest")
    return m


def check_drawn_from_census(audit_dir: Path, m: dict[str, JSON], census_dir: Path) -> None:
    """Refuse unless the audit names this census, its raw log is the one drawn from and the key is unchanged.

    Raises:
        ValueError: If any of these fails.
    """
    if m.get("census_run_id") != census_dir.name:
        raise ValueError(f"{audit_dir.name} was drawn from {m.get('census_run_id')!r}, not from {census_dir.name}")
    raw = census_dir / "raw.jsonl"
    if not raw.exists() or file_sha256(raw) != m.get("census_raw_sha256"):
        raise ValueError(f"the census raw log {raw} changed since the audit was drawn")
    key = audit_dir / "key" / "key.csv"
    if not key.exists() or file_sha256(key) != (m.get("outputs_sha256") or {}).get("key/key.csv"):
        raise ValueError(f"{key} changed since the audit was drawn")


def read_key(audit_dir: Path) -> pd.DataFrame:
    """Return the audit key: each pair's sheet id, item_key, part, inclusion probability, f, tie and author orders."""
    return pd.read_csv(audit_dir / "key" / "key.csv", dtype={"id": str, "item_key": str, "part": str})


def read_author_labels(path: Path, ids: Sequence[str]) -> dict[str, str]:
    """Return an author's label by sheet id.

    Raises:
        ValueError: On a missing file, ids that differ from the sheet's, or a label that is not exactly A or B.
    """
    if not path.exists():
        raise ValueError(f"{path} is not back yet: every author's labels are needed")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if Counter(r.get("id") for r in rows) != Counter(ids):
        raise ValueError(f"{path}: the ids differ from the sheet's (a row is missing, extra or repeated)")
    labels = {r["id"]: r.get("label") or "" for r in rows}
    bad = sorted(i for i, v in labels.items() if v not in LABELS)
    if bad:
        raise ValueError(f"{path}: {len(bad)} rows need a label of exactly A or B (ids {bad[:5]})")
    return labels


def read_labelled_audit(audit_dir: Path, census_dir: Path) -> LabelledAudit:
    """Return the audit once it passes the gate: drawn from ``census_dir``, unchanged and labelled by every author.

    Raises:
        ValueError: If it does not pass.
    """
    m = read_audit_manifest(audit_dir)
    check_drawn_from_census(audit_dir, m, census_dir)
    key = read_key(audit_dir)
    ids = key.id.tolist()
    labels = {a: read_author_labels(audit_dir / "labels" / f"{a}.csv", ids) for a in m["authors"]}
    return LabelledAudit(m, key, labels)
