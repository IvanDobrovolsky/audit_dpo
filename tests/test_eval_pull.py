"""Tests of eval/pull.py: the pinned runs' files and losses are copied into runs/ where it lacks lines; the rest kept."""

import pytest

import audit_dpo.config
from audit_dpo.eval import pull

FILES = {  # one run's files in the pinned eval revision
    "qwen3-1.7b/sft/seed42/generations.jsonl": "a reply\n",
    "qwen3-1.7b/sft/seed42/gen_summary.json": "{}\n",
    "qwen3-1.7b/hardness_2fold/seed42/pair_losses_heldout.parquet": "losses\n",  # no replies: not a run
    "eval/gpt-6-luna/qwen3-1.7b_sft_seed42.jsonl": '{"status": "ok"}\n',
}


@pytest.fixture
def runs(monkeypatch, tmp_path):
    """Pin a fake eval revision holding one run's files, and return an empty runs folder."""
    monkeypatch.setattr(audit_dpo.config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path / "runs")
    for name, text in FILES.items():
        path = audit_dpo.config.REVISIONS["eval"].folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    return tmp_path / "runs"


def test_the_pinned_files_absent_from_runs_are_copied_and_a_log_with_calls_added_is_kept(runs):
    log = runs / "eval" / "gpt-6-luna" / "qwen3-1.7b_sft_seed42.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text('{"status": "ok"}\n{"status": "ok"}\n', encoding="utf-8")  # a call logged after the pinned one
    assert pull.main() == list(FILES)[:3]
    assert all((runs / name).read_text(encoding="utf-8") == FILES[name] for name in list(FILES)[:3])
    assert log.read_text(encoding="utf-8").count("ok") == 2
    assert pull.main() == []


def test_a_copy_the_pinned_one_extends_is_replaced_and_one_that_differs_is_kept(runs):
    replies, summary = runs / "qwen3-1.7b/sft/seed42/generations.jsonl", runs / "qwen3-1.7b/sft/seed42/gen_summary.json"
    pinned = audit_dpo.config.REVISIONS["eval"].folder / "qwen3-1.7b/sft/seed42/generations.jsonl"
    pinned.write_text("a reply\nan Arena-Hard-Auto reply\n", encoding="utf-8", newline="\n")  # published after
    replies.parent.mkdir(parents=True)
    replies.write_text("a reply\n", encoding="utf-8", newline="\n")
    summary.write_text('{"changed": true}\n', encoding="utf-8", newline="\n")  # jobs.check_extends_pinned reports it
    assert "qwen3-1.7b/sft/seed42/generations.jsonl" in pull.main()
    assert replies.read_text(encoding="utf-8") == "a reply\nan Arena-Hard-Auto reply\n"
    assert summary.read_text(encoding="utf-8") == '{"changed": true}\n'


def test_no_pinned_eval_revision_stops(monkeypatch, tmp_path):
    monkeypatch.setattr(audit_dpo.config, "REPO_ROOT", tmp_path)
    with pytest.raises(SystemExit, match="run make data first"):
        pull.main()
