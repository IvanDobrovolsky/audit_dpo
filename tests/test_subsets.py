"""Tests for the length-arm training subsets (audit_dpo/subsets.py): Easy-50, Rand-50, Len-50 and Easy-Len-50.

The unit tests use small fake frames and compare against short, separate versions of each rule written out here
(the hash is computed with hashlib, not ``sampling.h``). The last test rebuilds the real subsets from the pinned data
and is skipped when the downloads are absent.
"""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from audit_dpo import constants, frame, subsets, uf_source

C = constants.load()
UF = constants.repo_path(C["inputs"]["uf_binarized"]["local"])
SEL = constants.repo_path(C["inputs"]["selector"]["local"])
RAW = [constants.repo_path(pin["local"]) for name, pin in C["inputs"].items() if name.startswith("uf_raw_")]
SUMMARY = constants.repo_path("experiment_03_length_vs_hardness/results/length_subsets.json")
needs_data = pytest.mark.skipif(
    not (UF.exists() and SEL.exists() and RAW and all(p.exists() for p in RAW)), reason="pinned data not present"
)

SEED = "test-seed"
CELLS = ["len_group", "longer", "regime"]


def _h(purpose, key, seed=SEED):
    """The protocol hash sha256(seed|purpose|key), written out instead of calling sampling.h."""
    return hashlib.sha256(f"{seed}|{purpose}|{key}".encode()).hexdigest()


def _cfg(n, **over):
    return {
        "version": 1,
        "seed": SEED,
        "size": n - n // 2,
        "n_groups": 10,
        "len50_cells": CELLS,
        "draw": 0,
        "purposes": {"rand50": "rand50", "len50": "len50"},
        **over,
    }


def _fake(n=201, rng_seed=0):
    """A fake frame like ``frame.build_frame``'s: unique ranks, H50 = the hardest n // 2, many equal totals."""
    rng = np.random.default_rng(rng_seed)
    rank = rng.permutation(n)
    fr = pd.DataFrame(
        {
            "prompt_id": [f"p{i:04d}" for i in rng.permutation(n)],
            "uf_row": np.arange(n),
            "rank": rank,
            "lc": rng.integers(0, 60, n),
            "lr": rng.integers(0, 60, n),
            "tie": rng.random(n) < 0.2,
            "in_h50": rank >= n - n // 2,
        }
    )
    regime = pd.Series(np.where(rng.random(n) < 0.4, "task", "chat"))
    return fr, regime


def _len50_reference(cells, in_easy50, key, purpose):
    """Per cell: sort the cell's keys by hash and take as many as Easy-50 has in the cell."""
    picked = set()
    for _, cell in cells.groupby(list(cells.columns)):
        quota = int(in_easy50.loc[cell.index].sum())
        picked |= set(sorted(key.loc[cell.index], key=lambda k: _h(purpose, k))[:quota])
    return key.isin(picked)


def _first(mask):
    return mask[mask].index[0]


@pytest.fixture(scope="module")
def fake_table():
    fr, regime = _fake()
    return subsets.build(fr, regime, _cfg(len(fr)))


# ----------------------------------------------------------------------------------------------- the pieces


def test_purpose_and_keys():
    cfg = _cfg(10)
    assert subsets.purpose("rand50", cfg) == "rand50"
    assert subsets.purpose("len50", {**cfg, "draw": 2}) == "len50-d2"
    with pytest.raises(ValueError):
        subsets.purpose("rand50", {**cfg, "draw": -1})
    assert subsets.keys(pd.Series(["a", "b"])).tolist() == ["uf:a", "uf:b"]


def test_length_groups_sort_by_total_then_prompt_id():
    # sorted: (1,a) (2,c) (3,b) (3,d) (3,f) (4,e) (5,g); position i -> group (3 * i) // 7 = 0 0 0 1 1 2 2
    idx = [70, 10, 30, 40, 50, 20, 60]
    total = pd.Series([5, 1, 3, 3, 3, 2, 4], index=idx)
    pid = pd.Series(["g", "a", "d", "b", "f", "c", "e"], index=idx)
    g = subsets.length_groups(total, pid, 3)
    assert g.index.tolist() == idx
    assert g.tolist() == [2, 0, 1, 0, 1, 0, 2]  # the three pairs with total 3 are split at the edge by prompt_id
    rev = subsets.length_groups(total[::-1], pid[::-1], 3)
    assert rev.sort_index().equals(g.sort_index())  # input order does not matter


def test_length_groups_have_equal_counts():
    n = 60679
    g = subsets.length_groups(pd.Series(np.zeros(n, dtype=np.int64)), pd.Series([f"p{i:05d}" for i in range(n)]), 10)
    assert np.bincount(g).tolist() == [6068] * 9 + [6067]


def test_length_groups_refuse_bad_input():
    with pytest.raises(ValueError, match="unique"):
        subsets.length_groups(pd.Series([1, 2]), pd.Series(["a", "a"]), 2)
    for n_groups in (0, 3):
        with pytest.raises(ValueError):
            subsets.length_groups(pd.Series([1, 2]), pd.Series(["a", "b"]), n_groups)


def test_longer():
    idx = [5, 6, 7, 8]
    out = subsets.longer(pd.Series([3, 1, 2, 0], index=idx), pd.Series([1, 3, 2, 0], index=idx))
    assert out.tolist() == ["chosen", "rejected", "equal", "equal"] and out.index.tolist() == idx


def test_rand50_is_the_hash_order_prefix():
    key = pd.Series([f"uf:p{i:03d}" for i in range(100)], index=range(100, 200))
    expected = set(sorted(key, key=lambda k: _h("rand50", k))[:30])
    got = subsets.rand50(key, 30, "rand50", SEED)
    assert got.index.equals(key.index) and int(got.sum()) == 30 and set(key[got]) == expected
    rev = key[::-1]
    assert set(rev[subsets.rand50(rev, 30, "rand50", SEED)]) == expected  # input order does not matter
    assert set(key[subsets.rand50(key, 30, "rand50-d1", SEED)]) != expected  # another purpose is another draw


@pytest.mark.parametrize("cell_vars", [CELLS, ["len_group"], ["regime", "longer"]])
def test_len50_takes_easy50s_count_per_cell_in_hash_order(cell_vars):
    rng = np.random.default_rng(1)
    n = 300
    idx = rng.permutation(n) + 1000  # a shuffled, non-default index
    cells = pd.DataFrame(
        {
            "len_group": rng.integers(0, 5, n),
            "longer": rng.choice(["chosen", "rejected", "equal"], n),
            "regime": rng.choice(["chat", "task"], n),
        },
        index=idx,
    )[cell_vars]
    in_easy50 = pd.Series(rng.random(n) < 0.5, index=idx)
    key = pd.Series([f"uf:p{i:03d}" for i in range(n)], index=idx)
    got = subsets.len50(cells, in_easy50, key, "len50", SEED)
    assert got.index.equals(key.index) and int(got.sum()) == int(in_easy50.sum())
    assert got.tolist() == _len50_reference(cells, in_easy50, key, "len50").tolist()


def test_len50_hand_example():
    # cell A: 4 pairs, 2 in Easy-50 -> the 2 lowest hashes in A, Easy-50 or not; cell B: no Easy-50 pairs -> none
    key = pd.Series([f"uf:{c}" for c in "abcdef"])
    cells = pd.DataFrame({"regime": ["A", "A", "A", "A", "B", "B"]})
    in_easy50 = pd.Series([True, True, False, False, False, False])
    got = subsets.len50(cells, in_easy50, key, "len50", SEED)
    lowest = set(sorted(key[:4], key=lambda k: _h("len50", k))[:2])
    assert set(key[got]) == lowest
    full = subsets.len50(cells, pd.Series([True] * 4 + [False] * 2), key, "len50", SEED)
    assert full.tolist() == [True] * 4 + [False] * 2  # a quota never exceeds its cell
    with pytest.raises(ValueError, match="unique"):
        subsets.len50(cells, in_easy50, pd.Series(["uf:a"] * 6), "len50", SEED)


def test_easylen50_keeps_the_easiest_half_of_each_group_rounding_up():
    # group 0: ranks 5, 0, 3 -> keep ceil(3/2) = 2 (ranks 0, 3); group 1: ranks 6, 1, 2, 4 -> keep 2 (ranks 1, 2)
    idx = [9, 8, 7, 6, 5, 4, 3]
    g = pd.Series([0, 0, 0, 1, 1, 1, 1], index=idx)
    out = subsets.easylen50(g, pd.Series([5, 0, 3, 6, 1, 2, 4], index=idx))
    assert out.index.tolist() == idx
    assert out.tolist() == [False, True, True, False, True, True, False]
    with pytest.raises(ValueError, match="unique"):
        subsets.easylen50(g, pd.Series([0, 0, 1, 2, 3, 4, 5], index=idx))


# ----------------------------------------------------------------------------------------------- the whole table


def test_build_on_a_fake_frame(fake_table):
    fr, regime = _fake()
    n, cfg = len(fr), _cfg(len(fr))
    t = fake_table
    checks = subsets.check(t, cfg, n_frame=n, h50=n // 2)
    assert checks["length_group_sizes"] == [21] + [20] * 9  # one odd group, as in the real frame (6,067)
    assert list(t.columns) == subsets.TABLE_COLUMNS
    assert t.prompt_id.tolist() == sorted(fr.prompt_id)  # sorted by prompt_id, not by difficulty
    for col in ["tie", *[f"in_{a}" for a in subsets.ARMS]]:
        assert t[col].dtype == np.int64 and set(t[col]) <= {0, 1}

    # every row still belongs to its own pair
    m = t.merge(fr.assign(regime=regime), on="prompt_id", suffixes=("", "_fr"))
    for col in ["uf_row", "rank", "lc", "lr", "regime"]:
        assert (m[col] == m[f"{col}_fr"]).all(), col
    assert (m.tie == m.tie_fr.astype(int)).all() and (m.total == m.lc + m.lr).all()
    assert (m.in_easy50 == (~m.in_h50).astype(int)).all()
    sign = np.sign(m.lc - m.lr).map({1: "chosen", -1: "rejected", 0: "equal"})
    assert (m.longer == sign).all()

    # each arm against the separate versions above
    size = cfg["size"]
    ordered = t.sort_values(["total", "prompt_id"])
    assert (ordered.len_group.to_numpy() == (10 * np.arange(n)) // n).all()
    key = "uf:" + t.prompt_id
    assert set(key[t.in_rand50 == 1]) == set(sorted(key, key=lambda k: _h("rand50", k))[:size])
    assert (t.in_len50 == _len50_reference(t[CELLS], t.in_easy50 == 1, key, "len50").astype(int)).all()
    for _, grp in t.groupby("len_group"):
        keep = set(grp.nsmallest((len(grp) + 1) // 2, "rank").prompt_id)
        assert set(grp.prompt_id[grp.in_easylen50 == 1]) == keep
    assert all(int(t[f"in_{a}"].sum()) == size for a in subsets.ARMS)


def test_build_does_not_depend_on_row_order(fake_table):
    fr, regime = _fake()
    perm = np.random.default_rng(2).permutation(len(fr))
    shuffled = subsets.build(fr.iloc[perm], regime.iloc[perm], _cfg(len(fr)))
    pd.testing.assert_frame_equal(shuffled, fake_table)


def test_switches_length_only_cells_and_redraw(fake_table):
    fr, regime = _fake()
    n = len(fr)
    length_only = _cfg(n, len50_cells=["len_group"])
    t = subsets.build(fr, regime, length_only)
    subsets.check(t, length_only, n_frame=n, h50=n // 2)
    redraw = _cfg(n, draw=1)
    t1 = subsets.build(fr, regime, redraw)
    subsets.check(t1, redraw, n_frame=n, h50=n // 2)
    for col in ["in_easy50", "in_easylen50"]:
        assert t1[col].equals(fake_table[col])  # no randomness in these two
    for col in ["in_rand50", "in_len50"]:
        assert not t1[col].equals(fake_table[col])


def test_build_refuses_bad_settings():
    fr, regime = _fake(40)
    for cells in ([], ["foo"], ["regime", "regime"]):
        with pytest.raises(ValueError, match="len50_cells"):
            subsets.build(fr, regime, _cfg(40, len50_cells=cells))
    with pytest.raises(ValueError, match="regime"):
        subsets.build(fr, regime.replace({"chat": "other"}), _cfg(40))
    with pytest.raises(ValueError, match="regime"):
        subsets.build(fr, regime[:-1], _cfg(40))


# ----------------------------------------------------------------------------------------------- check() catches errors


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


# ----------------------------------------------------------------------------------------------- the real data

V1_SETTINGS = {
    "version": 1,
    "seed": "dpo-margin-audit|phase0|v1",
    "size": 30340,
    "n_groups": 10,
    "len50_cells": CELLS,
    "draw": 0,
    "purposes": {"rand50": "rand50", "len50": "len50"},
}


def test_settings_are_v1():
    cfg = subsets.config()
    assert cfg == V1_SETTINGS, "length_subsets settings changed: rebuild, then update the pins in this file"
    assert cfg["size"] == C["frame"]["n_frame"] - C["frame"]["h50"]


@needs_data
def test_real_subsets_match_the_recorded_build():
    """Rebuild the real subsets (the run of 2026-11-11) and compare with the pinned fingerprints and the summary."""
    fr = frame.build_frame(frame.load_uf(UF), frame.load_selector(SEL)).frame
    cfg = subsets.config()
    t = subsets.build(fr, uf_source.regime(uf_source.sources(fr.instruction)), cfg)
    checks = subsets.check(t, cfg, n_frame=C["frame"]["n_frame"], h50=C["frame"]["h50"])
    assert checks["length_group_sizes"] == [6068] * 9 + [6067]
    csv = t.to_csv(index=False, lineterminator="\n").encode("utf-8")
    assert hashlib.sha256(csv).hexdigest() == "5e9241b73d50a927bcb85ed2841b423863e4b55b2ab49cdf8a836ac80683e006"

    arms = subsets.balance(t)
    assert {a: v["pairs_sha256"] for a, v in arms.items()} == {
        "easy50": "48e6b1bb3fa9757bd231364287f0a5ef13efcde577a83143cab46f5fce7b5552",
        "rand50": "44db87553cb60964ece217561390252ac85caab13c097066b8248a093cc8359a",
        "len50": "985a92fb235ce247dd0b7c16a62e4e94449676af8716f714b3d8cd77874cf098",
        "easylen50": "347174718311c06f1af233a4edcfc519024095af9c5f32ac9c6913e7d20e2720",
    }
    assert arms["easy50"]["overlap"] == {"rand50": 15075, "len50": 16873, "easylen50": 26951}
    assert arms["rand50"]["overlap"] == {"easy50": 15075, "len50": 15270, "easylen50": 15093}
    assert arms["len50"]["overlap"] == {"easy50": 16873, "rand50": 15270, "easylen50": 15753}
    easy_groups = [1306, 2047, 2558, 2836, 3073, 3384, 3659, 3741, 3854, 3882]
    assert arms["easy50"]["per_length_group"] == arms["len50"]["per_length_group"] == easy_groups
    assert arms["easylen50"]["per_length_group"] == [3034] * 10
    assert json.loads(SUMMARY.read_text(encoding="utf-8"))["arms"] == json.loads(json.dumps(arms))
