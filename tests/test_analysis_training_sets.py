"""Tests of training_sets.py: each method's pairs by half, flips and class, on a small table and on the real one."""

import pandas as pd
import pytest

import audit_dpo.config
from experiment_02_label_swap import config
from experiment_02_label_swap.analysis import training_sets


def test_a_method_counts_its_pairs_by_half_flip_and_class():
    table = pd.DataFrame(
        {
            "slice": ["H50", "H50", "H50", "E20", None],
            "cls": ["Reversed", "Contested", "Confirmed", "Confirmed", None],
            "flip": [1, 0, 0, 0, 0],
            "in_easy50": [False, False, False, True, True],
        }
    )
    assert training_sets.composition(table, config.FLIPPED, None) == {
        "method": config.FLIPPED,
        "pairs": 5,
        "hard_half": 3,
        "easy_half": 2,
        "flipped": 1,
        "hard_reversed": 1,
        "hard_confirmed": 1,
        "hard_contested": 1,
        "hard_missing": 0,
    }
    selective = training_sets.composition(table, "selective_dpo", "in_easy50")
    assert (selective["pairs"], selective["hard_half"], selective["flipped"]) == (2, 0, 0)


def test_the_real_training_sets_split_as_experiment_1_counts():
    if not audit_dpo.config.INPUTS["panel_pairs"].path.exists():
        pytest.skip("needs data/ (make data)")
    table = training_sets.pairs()
    rows = {m: training_sets.composition(table, m, c) for m, c in config.METHODS.items()}
    assert rows["full_dpo"]["pairs"] == rows["audit_dpo"]["pairs"] == 60679 and rows["full_dpo"]["hard_half"] == 30339
    assert (
        rows["audit_dpo"]["flipped"] == rows["audit_dpo"]["hard_reversed"] == 4213 and rows["full_dpo"]["flipped"] == 0
    )
    assert rows["selective_dpo"]["hard_half"] == 0 and rows["selective_dpo"]["pairs"] == 30340
