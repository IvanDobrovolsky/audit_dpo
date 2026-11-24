"""Tests of build_subsets.py's outputs and of reproduce.py: the summary, and the build against the published table."""

import json

import pytest

from audit_dpo import config, results
from experiment_03_length_vs_hardness import build_subsets, length_vs_hardness, reproduce

TABLE = "prompt_id,in_easy50\np1,1\n"
PIN = {"repo": "auditdpo/length-subsets", "revision": "c0", "file": "t.csv", "local": "data/hf/t.csv"}


@pytest.fixture
def summary_path(monkeypatch, tmp_path):
    """Write to tmp_path, replace the build with a one-row table and pin no published table; return the summary path."""
    monkeypatch.setattr(build_subsets, "SUMMARY", tmp_path / "results" / "length_subsets.json")
    summary = {"settings": {}, "arms": {"easy50": {"n": 1}}}
    monkeypatch.setattr(build_subsets, "build_all", lambda: (TABLE, {build_subsets.SUMMARY: results.as_text(summary)}))
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "INPUTS", {})
    return build_subsets.SUMMARY


def publish(monkeypatch, tmp_path, text):
    """Pin a published table and, unless ``text`` is None, write it where ``make data`` puts it."""
    monkeypatch.setattr(config, "INPUTS", {build_subsets.PUBLISHED: PIN})
    if text is not None:
        (tmp_path / "data" / "hf").mkdir(parents=True)
        (tmp_path / PIN["local"]).write_text(text, encoding="utf-8", newline="")


def test_without_a_published_table_the_build_writes_only_the_summary(summary_path, tmp_path, capsys):
    for _ in range(2):
        build_subsets.main()
        assert json.loads(summary_path.read_text(encoding="utf-8"))["arms"] == {"easy50": {"n": 1}}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["results"]
    assert "no published table pinned yet" in capsys.readouterr().out


def test_a_build_equal_to_the_published_table_passes(summary_path, monkeypatch, tmp_path, capsys):
    publish(monkeypatch, tmp_path, TABLE)
    build_subsets.main()
    assert summary_path.exists() and "matches the published table" in capsys.readouterr().out


@pytest.mark.parametrize(
    "text,message", [("prompt_id,in_easy50\np1,0\n", "differs from the published one"), (None, "run `make data`")]
)
def test_a_build_unlike_the_published_table_stops_with_one_line(summary_path, monkeypatch, tmp_path, text, message):
    publish(monkeypatch, tmp_path, text)
    with pytest.raises(SystemExit, match=message) as e:
        build_subsets.main()
    assert "\n" not in str(e.value) and not summary_path.exists()


def test_the_comparison_is_byte_for_byte(summary_path, monkeypatch, tmp_path):
    publish(monkeypatch, tmp_path, TABLE.replace("\n", "\r\n"))
    with pytest.raises(SystemExit, match="differs"):
        build_subsets.main()


def test_compute_returns_the_summary_and_writes_nothing(summary_path, tmp_path):
    assert build_subsets.compute() == {
        summary_path: '{\n "settings": {},\n "arms": {\n  "easy50": {\n   "n": 1\n  }\n }\n}\n'
    }
    assert not any(tmp_path.iterdir())


def test_reproduce_passes_on_matching_files_and_fails_on_a_changed_or_missing_one(
    summary_path, monkeypatch, tmp_path, capsys
):
    lengths = tmp_path / "results" / "length_vs_hardness.json"
    monkeypatch.setattr(length_vs_hardness, "compute", lambda: {lengths: results.as_text({"uf_n": 2})})
    publish(monkeypatch, tmp_path, TABLE)
    build_subsets.main()
    results.write(length_vs_hardness.compute())
    capsys.readouterr()
    assert reproduce.main() == 0
    want = ["results/length_vs_hardness.json", "results/length_subsets.json", PIN["local"]]
    assert capsys.readouterr().out.splitlines() == [f"[same] {p}" for p in want]
    lengths.write_text(results.as_text({"uf_n": 3}), encoding="utf-8")
    assert reproduce.main() == 1 and "[differs] results/length_vs_hardness.json" in capsys.readouterr().out
    summary_path.unlink()
    assert reproduce.main() == 1 and "[missing] results/length_subsets.json" in capsys.readouterr().out
