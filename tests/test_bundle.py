"""Tests of Experiment 2's bundle.py: each method's pairs, Audit DPO's swaps, the size check and the pinned build."""

import json

import pandas as pd
import pytest
from conftest import needs_data

import audit_dpo.config
from experiment_02_label_swap import bundle, config


def fake_pairs():
    """Return four ranked pairs with their subset columns and flips."""
    return pd.DataFrame(
        {
            "prompt_id": ["p3", "p1", "p2", "p0"],
            "instruction": ["q3", "q1", "q2", "q0"],
            "chosen_text": ["c3", "c1", "c2", "c0"],
            "rejected_text": ["r3", "r1", "r2", "r0"],
            "in_easy50": [1, 1, 0, 0],
            "in_rand50": [0, 1, 1, 0],
            "in_len50": [1, 0, 0, 1],
            "in_easylen50": [0, 0, 1, 1],
            "flip": [1, 0, 1, 0],
        }
    )


def test_each_method_keeps_its_pairs_and_only_audit_dpo_swaps_the_flips():
    pairs = fake_pairs()
    kept = {m: list(bundle.training_set(pairs, m).prompt_id) for m in config.METHODS}
    assert kept == {
        "dpo": ["p0", "p1", "p2", "p3"],
        "selective_dpo": ["p1", "p3"],
        "audit_dpo": ["p0", "p1", "p2", "p3"],
        "rand50": ["p1", "p2"],
        "len50": ["p0", "p3"],
        "easylen50": ["p0", "p2"],
    }
    audit = bundle.training_set(pairs, "audit_dpo").set_index("prompt_id")
    assert list(audit.chosen) == ["c0", "c1", "r2", "r3"] and list(audit.rejected) == ["r0", "r1", "c2", "c3"]
    selective = bundle.training_set(pairs, "selective_dpo")
    assert list(selective.columns) == ["prompt_id", "prompt", "chosen", "rejected"]
    assert list(selective.chosen) == ["c1", "c3"]  # a flip is swapped only for Audit DPO


def test_the_check_stops_on_a_missing_subset_row_or_a_wrong_size(monkeypatch):
    pairs = fake_pairs()
    monkeypatch.setattr(audit_dpo.config, "N_PAIRS", 4)
    sets = {m: bundle.training_set(pairs, m) for m in config.METHODS}
    bundle.check(pairs, sets)
    with pytest.raises(SystemExit, match="training set sizes"):
        bundle.check(pairs, sets | {"rand50": sets["dpo"]})
    with pytest.raises(SystemExit, match="no length-subsets row"):
        bundle.check(pairs.assign(in_len50=[1, None, 0, 1]), sets)


@needs_data
def test_the_pinned_build(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    bundle.main()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    half = audit_dpo.config.N_PAIRS - audit_dpo.config.N_PAIRS // 2
    assert manifest["rows"] == {
        "dpo": audit_dpo.config.N_PAIRS,
        "selective_dpo": half,
        "audit_dpo": audit_dpo.config.N_PAIRS,
        "rand50": half,
        "len50": half,
        "easylen50": half,
        "validation": 2000,
    }
    dpo, audit = (pd.read_parquet(tmp_path / f"{m}.parquet").set_index("prompt_id") for m in ("dpo", "audit_dpo"))
    assert int((audit.chosen != dpo.chosen).sum()) == manifest["audit_dpo_swapped"] == 4213
