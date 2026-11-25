"""Tests of publish_answers.py on a fake panel run with a fake upload; conftest.py blocks the network."""

from test_panel import fake_judges, make_pairs

from audit_dpo import huggingface
from experiment_01_judge_panel import config, panel, publish_answers

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def test_main_uploads_the_answers_files_unchanged_with_a_card_and_prints_the_revision(exp1, monkeypatch, capsys):
    exp1.append(make_pairs())
    fake_judges(monkeypatch)
    panel.main()
    sent = []
    monkeypatch.setattr(huggingface, "upload", lambda repo, files: sent.append((repo, files)) or COMMIT)
    publish_answers.main()
    ((repo, files),) = sent
    assert repo == "panel-answers" and list(files) == ["README.md", "claude.jsonl", "gemini.jsonl", "llama.jsonl"]
    for judge in config.JUDGES:
        assert files[f"{judge}.jsonl"] == (config.ANSWERS / f"{judge}.jsonl").read_text(encoding="utf-8")
    card = files["README.md"]
    assert card.startswith("---\nlicense: mit\n---\n# Panel answers\n")
    assert "| Judge | Model | Jobs | ok | rejected | not A or B | Cost (USD) |" in card
    assert "| llama | meta-llama/llama-3.3-70b-instruct | 56 | 56 | 0 | 4 | 14.00 |" in card
    assert f'set revision="{COMMIT}"' in capsys.readouterr().out
