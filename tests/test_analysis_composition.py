"""Tests of composition.py: each method's pairs by half, flips and class, on a small table and on the real one."""

import pandas as pd
import pytest

import audit_dpo.config
from audit_dpo.analysis import composition
from audit_dpo.train import bundle


def test_a_method_counts_its_pairs_by_half_flip_and_class():
    table = pd.DataFrame(
        {
            "slice": ["H50", "H50", "H50", "E20", None],
            "cls": ["Reversed", "Contested", "Confirmed", "Confirmed", None],
            "flip": [1, 0, 0, 0, 0],
            "in_easy50": [False, False, False, True, True],
        }
    )
    assert composition.composition(table, audit_dpo.config.FLIPPED) == {
        "method": audit_dpo.config.FLIPPED,
        "pairs": 5,
        "difficult_half": 3,
        "easy_half": 2,
        "flipped": 1,
        "difficult_reversed": 1,
        "difficult_confirmed": 1,
        "difficult_contested": 1,
        "difficult_missing": 0,
    }
    selective = composition.composition(table, "selective_dpo")
    assert (selective["pairs"], selective["difficult_half"], selective["flipped"]) == (2, 0, 0)
    drop = composition.composition(table, audit_dpo.config.AUDIT_DROP)  # the contested difficult pair is left out
    assert (drop["pairs"], drop["difficult_half"], drop["flipped"], drop["difficult_contested"]) == (4, 2, 1, 0)


def test_the_real_training_sets_split_as_the_panel_counts():
    if not audit_dpo.config.INPUTS["panel_pairs"].path.exists():
        pytest.skip("needs data/ (make data)")
    table = bundle.ranked_pairs()
    rows = {m: composition.composition(table, m) for m in audit_dpo.config.TRAINING_SETS}
    assert (
        rows["full_dpo"]["pairs"] == rows["audit_dpo"]["pairs"] == 60679 and rows["full_dpo"]["difficult_half"] == 30339
    )
    assert (
        rows["audit_dpo"]["flipped"] == rows["audit_dpo"]["difficult_reversed"] == 4213
        and rows["full_dpo"]["flipped"] == 0
    )
    assert rows["selective_dpo"]["difficult_half"] == 0 and rows["selective_dpo"]["pairs"] == 30340
    drop = rows[audit_dpo.config.AUDIT_DROP]
    assert (drop["pairs"], drop["easy_half"], drop["flipped"]) == (43804, 30340, 4213)
    assert (drop["difficult_confirmed"], drop["difficult_contested"], drop["difficult_missing"]) == (9251, 0, 0)
