"""Tests of reproduce.py: every file is compared byte for byte, and a missing, changed or stray file fails the run."""

import io

import pandas as pd

from audit_dpo import config, reproduce
from audit_dpo.analysis import agreement, comparison, composition, direction, readings
from audit_dpo.eval import jobs, score


def test_compare_flags_missing_changed_and_stray_files_but_not_folders_or_dotfiles(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    (tmp_path / "a.csv").write_text("x,y\n1,2\n", encoding="utf-8", newline="\n")
    (tmp_path / "c.json").write_text("{}\n", encoding="utf-8", newline="\n")
    (tmp_path / "old.csv").write_text("", encoding="utf-8")
    (tmp_path / ".DS_Store").write_bytes(b"")
    (tmp_path / "figures").mkdir()
    table = tmp_path.parent / "table.parquet"
    table.write_bytes(b"PAR1")
    files = {tmp_path / "a.csv": "x,y\n1,2\n", tmp_path / "b.json": "{}\n", tmp_path / "c.json": '{"a": 1}\n'}
    assert reproduce.compare(files | {table: b"PAR1"}) == {
        tmp_path / "a.csv": True,
        tmp_path / "b.json": None,
        tmp_path / "c.json": False,
        table: True,
        tmp_path / "old.csv": False,
    }


def test_main_logs_each_check_and_passes_only_when_all_match(monkeypatch, tmp_path, logs):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "INPUTS", {})
    monkeypatch.setattr(config, "REVISIONS", {})
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    config.RESULTS.mkdir()
    (config.RESULTS / "panel_summary.json").write_text("{}\n", encoding="utf-8", newline="\n")
    annotations = {tmp_path / "annotations" / "rater1.csv": True}
    monkeypatch.setattr(reproduce.audit, "checks", lambda: annotations)
    monkeypatch.setattr(reproduce, "panel_outputs", lambda: {config.RESULTS / "panel_summary.json": "{}\n"})
    monkeypatch.setattr(reproduce, "length_outputs", lambda: {config.RESULTS / "length_subsets.json": "{}\n"})
    monkeypatch.setattr(reproduce, "train_outputs", dict)
    monkeypatch.setattr(reproduce, "eval_outputs", dict)
    monkeypatch.setattr(reproduce, "figure_outputs", dict)
    downloads = []
    monkeypatch.setattr(reproduce.audit_dpo.huggingface, "main", lambda: downloads.append(1))
    assert reproduce.main() == 1 and downloads == [1]
    assert logs() == [
        "[same] annotations/rater1.csv",
        "[same] results/panel_summary.json",
        "[missing] results/length_subsets.json",
    ]
    (config.RESULTS / "length_subsets.json").write_text("{}\n", encoding="utf-8", newline="\n")
    assert reproduce.main() == 0
    annotations[tmp_path / "annotations" / "rater1.csv"] = False
    assert reproduce.main() == 1 and "[differs] annotations/rater1.csv" in "\n".join(logs())


def test_the_direction_table_is_recomputed_from_the_differences_recomputed_in_memory(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    gamed = config.INPUTS["alpaca_eval_gamed"].path
    gamed.parent.mkdir(parents=True)
    gamed.write_text("model\n", encoding="utf-8")
    differences = "model,seed,judge,arm,baseline,statistic,difference,ci95_low,ci95_high,complete\n"
    differences += "qwen3-1.7b,42,gpt-4o,audit_dpo,full_dpo,ae_lc_win_rate,2.5,1.5,3.5,True\n"
    monkeypatch.setattr(jobs, "pulled", lambda root: {})
    monkeypatch.setattr(score, "score_all", lambda root, pulled, gamed: ({}, pd.DataFrame()))
    monkeypatch.setattr(score, "results_text", lambda results: "arm\nsft\n")
    monkeypatch.setattr(comparison, "differences_text", lambda tables, gamed: differences)
    monkeypatch.setattr(readings, "table_text", lambda runs, gaps: "")
    monkeypatch.setattr(agreement, "outputs", lambda root: {})
    monkeypatch.setattr(composition, "table_text", lambda: "")
    found = reproduce.eval_outputs()[direction.OUT]
    row = "qwen3-1.7b,42,gpt-4o,audit_dpo,full_dpo,2.5,1.5,3.5,,,,,,,not run,not run,not run,True"
    assert found == direction.table_text(pd.read_csv(io.StringIO(differences))) and found.split("\n")[1] == row


def test_a_missing_label_file_is_reported_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(reproduce.audit.config, "LABELS", tmp_path)
    (tmp_path / "audit_draw.csv").write_text("id\n")
    found = reproduce.audit.checks()
    assert found[tmp_path / "audit_draw.csv"] is True and found[tmp_path / "rater1.csv"] is None
