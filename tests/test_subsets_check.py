"""Tests that subsets.check() stops on a broken training-subset table."""

import pandas as pd
import pytest
from test_subsets import CELLS, _cfg, _fake, _first

import subsets


@pytest.fixture(scope="module")
def fake_table():
    fr, regime = _fake()
    return subsets.build(fr, regime, _cfg(len(fr)))


def _swap(t, col, take_out, put_in):
    """Move one pair out of an arm and another one in, so the arm keeps its size."""
    t.loc[[_first(take_out), _first(put_in)], col] = [0, 1]


def _drop_one(t):
    t.loc[_first(t.in_rand50 == 1), "in_rand50"] = 0


def _duplicate_prompt_id(t):
    t.loc[1, "prompt_id"] = t.prompt_id[0]


def _swap_easy50(t):
    _swap(t, "in_easy50", t.in_easy50 == 1, t.in_easy50 == 0)


def _overlap_groups(t):
    i, j = t[t.len_group == 0].total.idxmin(), t[t.len_group == 9].total.idxmax()
    t.loc[[i, j], "len_group"] = [9, 0]


def _swap_rand50(t):
    _swap(t, "in_rand50", t.in_rand50 == 1, t.in_rand50 == 0)


def _len50_across_cells(t):
    out = _first(t.in_len50 == 1)
    _swap(
        t, "in_len50", pd.Series(t.index == out, index=t.index), (t.in_len50 == 0) & (t.len_group != t.len_group[out])
    )


def _len50_within_a_cell(t):
    for _, g in t.groupby(CELLS):
        if 0 < g.in_len50.sum() < len(g):
            return _swap(t, "in_len50", g.in_len50 == 1, g.in_len50 == 0)
    raise RuntimeError("no cell to break")


def _easylen50_across_groups(t):
    _swap(t, "in_easylen50", (t.in_easylen50 == 1) & (t.len_group == 0), (t.in_easylen50 == 0) & (t.len_group == 1))


def _easylen50_within_a_group(t):
    g = t[t.len_group == 0]
    _swap(t, "in_easylen50", g.in_easylen50 == 1, g.in_easylen50 == 0)


BREAKS = [
    (_drop_one, "rand50 has"),
    (_duplicate_prompt_id, "not unique"),
    (_swap_easy50, "Easy-50 is not"),
    (_overlap_groups, "overlap"),
    (_swap_rand50, "Rand-50 is not"),
    (_len50_across_cells, "cell counts"),
    (_len50_within_a_cell, "skipped pair comes before"),
    (_easylen50_across_groups, "expected ceil"),
    (_easylen50_within_a_group, "harder pair was kept"),
]


@pytest.mark.parametrize(("breaker", "message"), BREAKS, ids=[b.__name__.strip("_") for b, _ in BREAKS])
def test_check_catches_a_broken_table(fake_table, breaker, message):
    t = fake_table.copy()
    breaker(t)
    with pytest.raises(AssertionError, match=message):
        subsets.check(t, _cfg(201), n_frame=201, h50=100)


def test_check_catches_wrong_frame_size(fake_table):
    with pytest.raises(AssertionError, match="frame should have"):
        subsets.check(fake_table, _cfg(201), n_frame=202, h50=100)


def test_check_stops_when_rounding_up_overshoots():
    """Easy-Len-50 rounds up in each group, so it has exactly ``size`` pairs only if one group is odd (N odd).

    The real frame has one odd group (6,067). With 203 fake pairs, three of the ten groups are odd and the arm would
    get 103 pairs instead of 102: the build must stop, not hand out a subset of the wrong size.
    """
    fr, regime = _fake(203)
    t = subsets.build(fr, regime, _cfg(203))
    with pytest.raises(AssertionError, match="easylen50 has 103 pairs, expected 102"):
        subsets.check(t, _cfg(203), n_frame=203, h50=101)
