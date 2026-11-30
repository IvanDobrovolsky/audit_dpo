"""Tests of publish.py with a fake build and a fake upload; conftest.py blocks the network."""

from audit_dpo import config, huggingface
from audit_dpo.length import publish, subsets

TABLE = "prompt_id,in_easy50\np1,1\n"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def test_main_uploads_the_table_with_its_card(monkeypatch):
    monkeypatch.setattr(subsets, "build", lambda: (TABLE, "{}\n"))
    sent = []
    monkeypatch.setattr(huggingface, "upload", lambda repo, files: sent.append((repo, files)) or COMMIT)
    publish.main()
    assert sent == [("length-subsets", {"README.md": publish.CARD, "length_subsets.csv": TABLE})]
    assert config.INPUTS["length_subsets"].repo == f"{config.HF_ORG}/{publish.REPO}"


def test_the_card_names_the_license_the_columns_and_the_builder():
    assert publish.CARD.startswith("---\nlicense: mit\n---\n# Length subsets\n")
    for word in ("in_easy50", "in_rand50", "in_len50", "in_easylen50", "subsets.py"):
        assert word in publish.CARD
