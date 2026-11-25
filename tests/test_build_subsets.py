"""Tests of build_subsets.py and reproduce.py with a fake build: the published-table check and the compare."""

import pytest
from conftest import REV

from audit_dpo import config
from experiment_03_length_vs_hardness import build_subsets, length_vs_hardness, reproduce

TABLE = "prompt_id,in_easy50\np1,1\n"
SUMMARY = '{\n "arms": {}\n}\n'
REPORT = '{\n "uf_n": 2\n}\n'
PUBLISHED = f"data/hf/datasets/auditdpo/length-subsets/{REV}/t.csv"


@pytest.fixture
def root(monkeypatch, tmp_path):
    """Put the results and the published table under tmp_path, and replace the build and the report with fakes."""
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    pin = config.Pin(repo="auditdpo/length-subsets", revision=REV, file="t.csv")
    monkeypatch.setattr(config, "INPUTS", {"length_subsets": pin})
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(build_subsets, "SUMMARY", tmp_path / "results" / "length_subsets.json")
    monkeypatch.setattr(length_vs_hardness, "OUT", tmp_path / "results" / "length_vs_hardness.json")
    monkeypatch.setattr(build_subsets, "build", lambda: (TABLE, SUMMARY))
    monkeypatch.setattr(length_vs_hardness, "report", lambda: REPORT)
    return tmp_path


def publish(root, text):
    """Write the published table where ``make data`` puts it."""
    (root / PUBLISHED).parent.mkdir(parents=True)
    (root / PUBLISHED).write_bytes(text.encode())


def test_a_build_equal_to_the_published_table_writes_the_summary(root, capsys):
    publish(root, TABLE)
    build_subsets.main()
    assert build_subsets.SUMMARY.read_text() == SUMMARY and "is the published one" in capsys.readouterr().out


@pytest.mark.parametrize("text", ["prompt_id,in_easy50\np1,0\n", TABLE.replace("\n", "\r\n")])
def test_a_build_unlike_the_published_table_stops_with_one_line_and_writes_nothing(root, text):
    publish(root, text)
    with pytest.raises(SystemExit, match="differs from the published one") as stop:
        build_subsets.main()
    assert "\n" not in str(stop.value) and not build_subsets.SUMMARY.exists()


def test_reproduce_passes_on_matching_files_and_fails_on_a_changed_one(root, capsys):
    publish(root, TABLE)
    build_subsets.main()
    length_vs_hardness.OUT.write_text(REPORT)
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        reproduce.main()
    want = ["results/length_vs_hardness.json", "results/length_subsets.json", PUBLISHED]
    assert stop.value.code == 0 and capsys.readouterr().out.splitlines() == [f"[same] {p}" for p in want]
    length_vs_hardness.OUT.write_text(REPORT.replace("2", "3"))
    with pytest.raises(SystemExit) as stop:
        reproduce.main()
    assert stop.value.code == 1 and "[differs] results/length_vs_hardness.json" in capsys.readouterr().out
