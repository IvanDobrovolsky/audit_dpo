"""Tests of publish_subsets.py with a fake build and a fake upload; conftest.py blocks the network."""

import ast

from audit_dpo import config, huggingface
from experiment_03_length_vs_hardness import build_subsets, publish_subsets

TABLE = "prompt_id,in_easy50\np1,1\n"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def test_main_uploads_the_built_table_and_prints_the_pin(monkeypatch, capsys):
    monkeypatch.setattr(build_subsets, "build_all", lambda: (TABLE, {}))
    sent = []

    def upload(repo, local_file, path_in_repo, card):
        sent.append((repo, local_file.read_text(encoding="utf-8"), path_in_repo, card))
        return COMMIT

    monkeypatch.setattr(huggingface, "upload", upload)
    publish_subsets.main()
    assert sent == [("length-subsets", TABLE, "length_subsets.csv", publish_subsets.CARD)]
    out = capsys.readouterr().out
    assert f"at commit {COMMIT}" in out
    entry = ast.literal_eval("{" + out.split("config.py:\n", 1)[1] + "}")
    repo = f"{config.HF_ORG}/length-subsets"
    assert entry == {
        build_subsets.PUBLISHED: {
            "repo": repo,
            "revision": COMMIT,
            "file": "length_subsets.csv",
            "local": f"data/hf/datasets/{repo}/{COMMIT}/length_subsets.csv",
        }
    }


def test_the_card_names_the_license_the_columns_and_the_builder():
    assert publish_subsets.CARD.startswith("---\nlicense: mit\n---\n# Length subsets\n")
    for word in ("in_easy50", "in_rand50", "in_len50", "in_easylen50", "build_subsets.py"):
        assert word in publish_subsets.CARD
