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
    flipped = composition.composition(table, "confirmedflipped_dpo")  # the contested difficult pair is left out
    assert (flipped["pairs"], flipped["difficult_half"], flipped["flipped"], flipped["difficult_contested"]) == (
        4,
        2,
        1,
        0,
    )
    confirmed = composition.composition(table, "confirmed_dpo")  # the reversed one too, and nothing is flipped
    assert (confirmed["pairs"], confirmed["difficult_confirmed"], confirmed["flipped"]) == (3, 1, 0)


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
    flipped = rows["confirmedflipped_dpo"]
    assert (flipped["pairs"], flipped["easy_half"], flipped["flipped"]) == (43804, 30340, 4213)
    assert (flipped["difficult_confirmed"], flipped["difficult_contested"], flipped["difficult_missing"]) == (
        9251,
        0,
        0,
    )
    confirmed = rows["confirmed_dpo"]
    assert (confirmed["pairs"], confirmed["easy_half"], confirmed["flipped"]) == (39591, 30340, 0)
    assert (confirmed["difficult_confirmed"], confirmed["difficult_reversed"], confirmed["difficult_contested"]) == (
        9251,
        0,
        0,
    )
