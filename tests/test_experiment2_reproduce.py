"""Tests of Experiment 2's reproduce.py: each results file is compared byte for byte with its recomputed text."""

from experiment_02_label_swap import config, reproduce


def test_reproduce_passes_only_when_every_results_file_matches(monkeypatch, tmp_path, logs):
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    monkeypatch.setattr(reproduce, "outputs", lambda: {"a.csv": "x,y\n1,2\n", "b.json": "{}\n"})
    (tmp_path / "a.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    assert reproduce.main() == 1  # b.json is missing
    (tmp_path / "b.json").write_text("{}\n", encoding="utf-8")
    assert reproduce.main() == 0
    (tmp_path / "b.json").write_text('{"changed": 1}\n', encoding="utf-8")
    assert reproduce.main() == 1
    out = "\n".join(logs())
    assert (
        "[missing] experiment_02_label_swap/results/b.json" in out
        and "[differs] experiment_02_label_swap/results/b.json" in out
    )
