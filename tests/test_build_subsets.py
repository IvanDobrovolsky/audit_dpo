"""Tests of build_subsets.py's run folder: a fresh manifest on every run, and no run folder with another table touched."""

import hashlib
import json

import pytest

import build_subsets as bs

TABLE = "prompt_id,in_easy50\np1,1\n"


def _git(dirty):
    return {"commit": "c0ffee", "dirty": dirty, "code_uncommitted": [], "code_blobs": {}}


@pytest.fixture
def fake_build(monkeypatch, tmp_path):
    """Point the script at a temporary repo root and replace the build with a one-row table."""
    summary = {"settings": {}, "arms": {"easy50": {"n": 1}}, "csv_sha256": hashlib.sha256(TABLE.encode()).hexdigest()}
    monkeypatch.setattr(bs, "ROOT", tmp_path)
    monkeypatch.setattr(bs, "SUMMARY", tmp_path / "results" / "length_subsets.json")
    monkeypatch.setattr(bs, "verify_inputs", lambda: {"inputs": {}, "selector": {}})
    monkeypatch.setattr(bs, "build_all", lambda pins: (None, TABLE, summary))
    return tmp_path / "runs" / bs.RUN_ID


def test_every_run_records_the_current_tree(monkeypatch, fake_build):
    for dirty in (True, False):
        monkeypatch.setattr(bs.pipeline, "git_state", lambda files, d=dirty: _git(d))
        bs.main()
        manifest = json.loads((fake_build / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["git"] == _git(dirty)
        assert set(manifest["environment"]) >= {"python", "pandas", "numpy", "machine", "os"}
    assert (fake_build / "length_subsets.csv").read_text(encoding="utf-8") == TABLE


def test_a_run_folder_with_another_table_is_never_touched(monkeypatch, fake_build):
    monkeypatch.setattr(bs.pipeline, "git_state", lambda files: _git(False))
    fake_build.mkdir(parents=True)
    (fake_build / "length_subsets.csv").write_text("other\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="another table"):
        bs.main()
    assert sorted(p.name for p in fake_build.iterdir()) == ["length_subsets.csv"]
    assert not bs.SUMMARY.exists()
