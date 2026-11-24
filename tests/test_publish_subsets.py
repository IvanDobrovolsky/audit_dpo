"""Tests of publish_subsets.py with a fake build and a fake upload; conftest.py blocks the network."""

from audit_dpo import config, huggingface
from experiment_03_length_vs_hardness import build_subsets, publish_subsets

TABLE = "prompt_id,in_easy50\np1,1\n"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def test_main_uploads_the_table_with_its_card_and_prints_the_revision_to_pin(monkeypatch, capsys):
    monkeypatch.setattr(build_subsets, "build", lambda: (TABLE, "{}\n"))
    sent = []
    monkeypatch.setattr(huggingface, "upload", lambda repo, files: sent.append((repo, files)) or COMMIT)
    publish_subsets.main()
    assert sent == [("length-subsets", {"README.md": publish_subsets.CARD, "length_subsets.csv": TABLE})]
    out = capsys.readouterr().out
    assert f"published {config.HF_ORG}/length-subsets at commit {COMMIT}" in out
    assert f'INPUTS["length_subsets"]["revision"] = "{COMMIT}"' in out
    assert config.INPUTS["length_subsets"]["repo"] == f"{config.HF_ORG}/{publish_subsets.REPO}"


def test_the_card_names_the_license_the_columns_and_the_builder():
    assert publish_subsets.CARD.startswith("---\nlicense: mit\n---\n# Length subsets\n")
    for word in ("in_easy50", "in_rand50", "in_len50", "in_easylen50", "build_subsets.py"):
        assert word in publish_subsets.CARD
