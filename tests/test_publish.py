"""Tests of publish.py on a fake panel run with a fake upload; conftest.py blocks the network."""

import io

import pandas as pd
from test_panel import fake_judges, make_pairs

from audit_dpo import huggingface
from experiment_01_judge_panel import config, panel, publish

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def test_main_uploads_one_table_with_a_card_and_a_rerun_after_pinning_it_reads_each_answer_once(
    exp1, monkeypatch, capsys
):
    exp1.append(make_pairs())
    fake_judges(monkeypatch)
    panel.main()
    before = {j: panel.read_answers(j) for j in config.JUDGES}
    sent = []
    monkeypatch.setattr(huggingface, "upload", lambda repo, files: sent.append((repo, files)) or COMMIT)
    publish.main()
    ((repo, files),) = sent
    assert repo == "panel" and list(files) == ["README.md", "panel.parquet"]
    table = pd.read_parquet(io.BytesIO(files["panel.parquet"]))
    assert list(table.columns) == ["judge", *panel.FIELDS] and len(table) == sum(map(len, before.values()))
    assert "| llama | meta-llama/llama-3.3-70b-instruct | 56 | 56 | 0 | 4 | 14.00 |" in files["README.md"]
    assert f'set revision="{COMMIT}"' in capsys.readouterr().out
    config.ANSWERS.write_bytes(files["panel.parquet"])  # pinned; the logs are still there
    for judge in config.JUDGES:
        after = panel.read_answers(judge)
        pd.testing.assert_frame_equal(after.fillna(-1), before[judge].fillna(-1), check_dtype=False)
