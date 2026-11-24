"""Tests of the blinding gate: the audit names this census, nothing changed since the draw, and every label is A or B."""

import json
import re

import pandas as pd
import pytest

import audit_labels as G
import config
from audit_dpo.hashspec import file_sha256

IDS = ["x1", "x2", "x3"]


def write_labelled_audit(audit_dir, census_dir, labels=None):
    """Write a minimal audit drawn from ``census_dir``: manifest, key and each author's label file (default all A)."""
    (audit_dir / "key").mkdir(parents=True)
    key = pd.DataFrame({"id": IDS, "item_key": [f"uf:p{i}" for i in range(len(IDS))], "part": "F"})
    key.to_csv(audit_dir / "key" / "key.csv", index=False)
    manifest = {
        "run_id": config.AUDIT_RUN,
        "kind": "audit",
        "census_run_id": census_dir.name,
        "census_raw_sha256": file_sha256(census_dir / "raw.jsonl"),
        "authors": list(config.AUTHORS),
        "outputs_sha256": {"key/key.csv": file_sha256(audit_dir / "key" / "key.csv")},
    }
    (audit_dir / "manifest.json").write_text(json.dumps(manifest))
    write_label_files(audit_dir, labels or {})


def write_label_files(audit_dir, labels):
    """Write labels/<author>.csv for every author; ``labels`` maps an author to its CSV text (default all A)."""
    (audit_dir / "labels").mkdir(exist_ok=True)
    for a in config.AUTHORS:
        text = labels.get(a, "id,label\n" + "".join(f"{i},A\n" for i in IDS))
        (audit_dir / "labels" / f"{a}.csv").write_bytes(text.encode())


@pytest.fixture
def census(tmp_path):
    census_dir = tmp_path / "runs" / config.CENSUS_RUN
    census_dir.mkdir(parents=True)
    (census_dir / "raw.jsonl").write_text('{"request_key": "k"}\n')
    return census_dir


def test_a_whole_audit_passes_and_returns_its_labels(census):
    audit = census.parent / config.AUDIT_RUN
    write_labelled_audit(audit, census, {"wen": "\ufeffid,label\r\nx3,B\r\nx1,A\r\nx2,B\r\n"})
    got = G.read_labelled_audit(audit, census)
    assert list(got.key.id) == IDS and set(got.labels) == set(config.AUTHORS)
    assert got.labels["wen"] == {"x1": "A", "x2": "B", "x3": "B"} and got.manifest["kind"] == "audit"


def test_refuses_an_audit_not_drawn_or_not_drawn_from_this_census(census):
    audit = census.parent / config.AUDIT_RUN
    with pytest.raises(ValueError, match="not back yet"):
        G.read_labelled_audit(audit, census)
    write_labelled_audit(audit, census)
    other = census.parent / "census-v0"
    other.mkdir()
    (other / "raw.jsonl").write_bytes((census / "raw.jsonl").read_bytes())
    with pytest.raises(ValueError, match=re.escape(f"drawn from {config.CENSUS_RUN!r}, not from census-v0")):
        G.read_labelled_audit(audit, other)
    (census / "raw.jsonl").write_text('{"request_key": "k2"}\n')
    with pytest.raises(ValueError, match="raw log .* changed since the audit was drawn"):
        G.read_labelled_audit(audit, census)


def test_refuses_a_changed_key(census):
    audit = census.parent / config.AUDIT_RUN
    write_labelled_audit(audit, census)
    key = audit / "key" / "key.csv"
    key.write_text(key.read_text().replace("x1", "x9"))
    with pytest.raises(ValueError, match="key.csv changed since the audit was drawn"):
        G.read_labelled_audit(audit, census)


@pytest.mark.parametrize(
    "text,match",
    [
        (None, "not back yet"),
        ("id,label\nx1,A\nx2,B\n", "missing, extra or repeated"),
        ("id,label\nx1,A\nx2,B\nx3,A\nx3,A\n", "missing, extra or repeated"),
        ("id,label\nx1,A\nx2,B\nx3,\n", "1 rows need a label of exactly A or B"),
        ("id,label\nx1,a\nx2,B\nx3,A\n", "exactly A or B"),
        ("id,label\nx1, A\nx2,B\nx3,A\n", "exactly A or B"),
        ("id,label\nx1,tie\nx2,B\nx3,A\n", "exactly A or B"),
        ("id\nx1\nx2\nx3\n", "3 rows need a label"),
    ],
)
def test_refuses_until_every_author_has_labelled_every_id_with_a_or_b(census, text, match):
    audit = census.parent / config.AUDIT_RUN
    write_labelled_audit(audit, census)
    if text is None:
        (audit / "labels" / "keshav.csv").unlink()
    else:
        write_label_files(audit, {"keshav": text})
    with pytest.raises(ValueError, match=match):
        G.read_labelled_audit(audit, census)
