"""Tests of train/publish.py: the card's configs and the upload, with no network."""

import json

import yaml

import audit_dpo.config
from audit_dpo import huggingface
from audit_dpo.train import bundle, publish

ROWS = {
    "full_dpo": 6,
    "selective_dpo": 3,
    "audit_dpo": 6,
    "rand50_dpo": 3,
    "len50_dpo": 3,
    "easylen50_dpo": 3,
    "confirmed_dpo": 5,
    "confirmedflipped_dpo": 4,
    "validation": 2,
}


def test_the_card_has_one_config_per_method_with_the_shared_validation_split():
    card = publish.card(ROWS)
    front = yaml.safe_load(card.split("---")[1])
    assert [c["config_name"] for c in front["configs"]] == list(audit_dpo.config.TRAINING_SETS)
    for c in front["configs"]:
        name = c["config_name"]
        assert c["data_files"] == [
            {"split": "train", "path": f"{name}.parquet"},
            {"split": "validation", "path": "validation.parquet"},
        ]
    flat = " ".join(card.split())  # the card's text without its line breaks
    assert (
        "| `audit_dpo` | 6 |" in card
        and "| `confirmed_dpo` | 5 |" in card
        and "| `confirmedflipped_dpo` | 4 |" in card
        and "swap the difficult pairs where all three judges" in flat
        and "`confirmed_dpo` keeps a difficult pair only where all three prefer the chosen answer, and" in flat
        and "`confirmedflipped_dpo` only where all three prefer the same answer" in flat
        and "H50, the difficult pairs, is the half that Selective DPO's released Qwen2.5-7B order ranks" in flat
        and "(2 pairs of UltraFeedback-binarized test_prefs)" in card
    )


def test_main_uploads_the_card_and_every_file_in_one_commit(monkeypatch, logs):
    files = {"dpo.parquet": b"t", "manifest.json": json.dumps({"rows": ROWS}).encode()}
    monkeypatch.setattr(bundle, "files", lambda: files)
    sent = []
    monkeypatch.setattr(huggingface, "upload", lambda repo, f: sent.append((repo, f)) or "c0ffee")
    publish.main()
    ((repo, uploaded),) = sent
    assert repo == publish.REPO == "train" and list(uploaded) == [
        "README.md",
        "dpo.parquet",
        "manifest.json",
    ]
