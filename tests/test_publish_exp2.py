"""Tests of Experiment 2's publish.py: the card's configs and the upload, with no network."""

import json

import yaml

from audit_dpo import huggingface
from experiment_02_label_swap import bundle, config, publish

ROWS = {
    "full_dpo": 6,
    "selective_dpo": 3,
    "audit_dpo": 6,
    "rand50_dpo": 3,
    "len50_dpo": 3,
    "easylen50_dpo": 3,
    "validation": 2,
}


def test_the_card_has_one_config_per_method_with_the_shared_validation_split():
    card = publish.card(ROWS)
    front = yaml.safe_load(card.split("---")[1])
    assert [c["config_name"] for c in front["configs"]] == list(config.METHODS)
    for c in front["configs"]:
        name = c["config_name"]
        assert c["data_files"] == [
            {"split": "train", "path": f"{name}.parquet"},
            {"split": "validation", "path": "validation.parquet"},
        ]
    assert "| `audit_dpo` | 6 |" in card and "(2 pairs of UltraFeedback-binarized test_prefs)" in card


def test_main_uploads_the_card_and_every_file_in_one_commit(monkeypatch, logs):
    files = {"dpo.parquet": b"t", "manifest.json": json.dumps({"rows": ROWS}).encode()}
    monkeypatch.setattr(bundle, "files", lambda: files)
    sent = []
    monkeypatch.setattr(huggingface, "upload", lambda repo, f: sent.append((repo, f)) or "c0ffee")
    publish.main()
    ((repo, uploaded),) = sent
    assert repo == "dpo-training-sets" and list(uploaded) == ["README.md", "dpo.parquet", "manifest.json"]
    assert 'TRAINING_SETS_REVISION = "c0ffee"' in "\n".join(logs())
