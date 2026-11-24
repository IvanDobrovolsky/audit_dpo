"""Tests of audit_dpo/results.py: the text of a results file, writing it, and comparing it with the copy on disk."""

import json

import pandas as pd
import pytest

from audit_dpo import config, results


def test_a_table_is_csv_with_newlines_no_index_and_rounded_floats():
    table = pd.DataFrame({"id": ["p1", "p2"], "x": [1 / 3, 2.0], "n": [1, 2]}, index=[5, 7])
    assert results.as_text(table) == "id,x,n\np1,0.333333,1\np2,2.0,2\n"


def test_a_value_is_indented_json_with_unicode_rounded_floats_and_a_final_newline():
    text = results.as_text({"κ": [1 / 3, 2, None], "name": "Ünïcode"})
    assert text == '{\n "κ": [\n  0.333333,\n  2,\n  null\n ],\n "name": "Ünïcode"\n}\n'
    assert json.loads(text) == {"κ": [0.333333, 2, None], "name": "Ünïcode"}


def test_nan_is_refused():
    with pytest.raises(ValueError):
        results.as_text({"x": float("nan")})


def test_write_makes_the_folders_and_writes_utf8_bytes(tmp_path):
    path = tmp_path / "a" / "b" / "r.json"
    results.write({path: "κ\n"})
    assert path.read_bytes() == "κ\n".encode()


def test_compare_reports_same_differs_and_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    same, changed, missing = (tmp_path / "results" / n for n in ("same.csv", "changed.csv", "missing.csv"))
    results.write({same: "a\n1\n", changed: "a\n2\n"})
    assert results.compare({same: "a\n1\n"})
    assert not results.compare({same: "a\n1\n", changed: "a\n1\n", missing: "a\n"})
    out = capsys.readouterr().out.splitlines()
    assert out == ["[same] results/same.csv", "[same] results/same.csv", "[differs] results/changed.csv"] + [
        "[missing] results/missing.csv"
    ]
    assert not missing.exists() and changed.read_text() == "a\n2\n"


def test_compare_is_byte_for_byte(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    path = tmp_path / "r.csv"
    path.write_bytes(b"a\r\n1\r\n")
    assert not results.compare({path: "a\n1\n"}) and capsys.readouterr().out == "[differs] r.csv\n"
