"""Tests of the training subsets Easy-50, Rand-50, Len-50 and Easy-Len-50, against separate versions of each rule."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from conftest import REV, needs_data

import audit_dpo.config
from audit_dpo import ultrafeedback
from audit_dpo.length import config, subsets

IN_COLUMNS = [f"in_{arm}" for arm in subsets.ARMS]


def h(purpose, key):
    """The sampling hash sha256(seed|purpose|key), written out instead of calling sampling.hash_hex."""
    return hashlib.sha256(f"{audit_dpo.config.SEED}|{purpose}|{key}".encode()).hexdigest()


def fake_pairs(n=201, seed=0):
    """Fake ranked pairs: unique ranks, H50 = the hardest n // 2, many equal totals, and a regime per pair."""
    rng = np.random.default_rng(seed)
    rank = rng.permutation(n)
    return pd.DataFrame(
        {
            "prompt_id": [f"p{i:04d}" for i in rng.permutation(n)],
            "uf_row": np.arange(n),
            "rank": rank,
            "lc": rng.integers(0, 60, n),
            "lr": rng.integers(0, 60, n),
            "tie": rng.random(n) < 0.2,
            "in_h50": rank >= n - n // 2,
            "regime": np.where(rng.random(n) < 0.4, "task", "chat"),
        }
    )


def len50_reference(cells, in_easy50, key):
    """Per cell: sort the cell's keys by hash and take as many as Easy-50 has in the cell."""
    picked = set()
    for _, cell in cells.groupby(list(cells.columns)):
        quota = int(in_easy50.loc[cell.index].sum())
        picked |= set(sorted(key.loc[cell.index], key=lambda k: h("len50", k))[:quota])
    return key.isin(picked)


@pytest.fixture(scope="module")
def fake_table():
    return subsets.table(fake_pairs())


# ----------------------------------------------------------------------------------------------- the pieces


def test_purpose_is_the_name_unless_redrawn(monkeypatch):
    assert subsets.purpose("rand50") == "rand50"
    monkeypatch.setattr(config, "DRAW", 2)
    assert subsets.purpose("len50") == "len50-d2"


def test_length_groups_sort_by_total_then_prompt_id(monkeypatch):
    # sorted: (1,a) (2,c) (3,b) (3,d) (3,f) (4,e) (5,g); position i -> group (3 * i) // 7 = 0 0 0 1 1 2 2
    monkeypatch.setattr(config, "N_GROUPS", 3)
    t = pd.DataFrame({"total": [5, 1, 3, 3, 3, 2, 4], "prompt_id": list("gadbfce")}, index=[70, 10, 30, 40, 50, 20, 60])
    groups = subsets.length_groups(t)
    assert groups.index.tolist() == t.index.tolist()
    assert groups.tolist() == [2, 0, 1, 0, 1, 0, 2]  # the three pairs with total 3 are split at the edge by prompt_id


def test_length_groups_have_equal_counts():
    n = 60679
    t = pd.DataFrame({"total": np.zeros(n, dtype=np.int64), "prompt_id": [f"p{i:05d}" for i in range(n)]})
    assert np.bincount(subsets.length_groups(t)).tolist() == [6068] * 9 + [6067]


@pytest.mark.parametrize("cells", [["len_group", "longer", "regime"], ["len_group"], ["regime", "longer"]])
def test_len50_takes_easy50s_count_per_cell_in_hash_order(monkeypatch, cells):
    monkeypatch.setattr(config, "LEN50_CELLS", cells)
    rng = np.random.default_rng(1)
    n = 300
    t = pd.DataFrame(
        {
            "len_group": rng.integers(0, 5, n),
            "longer": rng.choice(["chosen", "rejected", "equal"], n),
            "regime": rng.choice(["chat", "task"], n),
            "in_easy50": rng.random(n) < 0.5,
        },
        index=rng.permutation(n) + 1000,  # a shuffled, non-default index
    )
    key = pd.Series([f"uf:p{i:03d}" for i in range(n)], index=t.index)
    got = subsets.len50(t, key)
    assert got.index.equals(t.index) and int(got.sum()) == int(t.in_easy50.sum())
    assert got.tolist() == len50_reference(t[cells], t.in_easy50, key).tolist()


def test_len50_hand_example(monkeypatch):
    # cell A: 4 pairs, 2 in Easy-50 -> the 2 lowest hashes in A, Easy-50 or not; cell B: no Easy-50 pairs -> none
    monkeypatch.setattr(config, "LEN50_CELLS", ["regime"])
    key = pd.Series([f"uf:{c}" for c in "abcdef"])
    t = pd.DataFrame({"regime": list("AAAABB"), "in_easy50": [True, True, False, False, False, False]})
    assert set(key[subsets.len50(t, key)]) == set(sorted(key[:4], key=lambda k: h("len50", k))[:2])
    full = t.assign(in_easy50=[True] * 4 + [False] * 2)
    assert subsets.len50(full, key).tolist() == [True] * 4 + [False] * 2  # a quota never exceeds its cell


def test_easylen50_keeps_the_easiest_half_of_each_group_rounding_up():
    # group 0: ranks 5, 0, 3 -> keep ceil(3/2) = 2 (ranks 0, 3); group 1: ranks 6, 1, 2, 4 -> keep 2 (ranks 1, 2)
    t = pd.DataFrame({"len_group": [0, 0, 0, 1, 1, 1, 1], "rank": [5, 0, 3, 6, 1, 2, 4]}, index=[9, 8, 7, 6, 5, 4, 3])
    kept = subsets.easylen50(t)
    assert kept.index.tolist() == t.index.tolist()
    assert kept.tolist() == [False, True, True, False, True, True, False]


# ----------------------------------------------------------------------------------------------- the whole table


def test_table_on_fake_pairs(fake_table):
    pairs = fake_pairs()
    t, n, size = fake_table, len(pairs), len(pairs) - len(pairs) // 2
    assert list(t.columns) == subsets.COLUMNS
    assert t.prompt_id.tolist() == sorted(pairs.prompt_id)  # sorted by prompt_id, not by difficulty
    for column in ["tie", *IN_COLUMNS]:
        assert t[column].dtype == np.int64 and set(t[column]) <= {0, 1}

    # every row still belongs to its own pair
    m = t.merge(pairs, on="prompt_id", suffixes=("", "_pair"))
    for column in ["uf_row", "rank", "lc", "lr", "regime"]:
        assert (m[column] == m[f"{column}_pair"]).all(), column
    assert (m.tie == m.tie_pair.astype(int)).all() and (m.total == m.lc + m.lr).all()
    assert (m.in_easy50 == (~m.in_h50).astype(int)).all()
    assert (m.longer == np.sign(m.lc - m.lr).map({1: "chosen", -1: "rejected", 0: "equal"})).all()

    # each subset against the separate versions above
    assert (t.sort_values(["total", "prompt_id"]).len_group.to_numpy() == (10 * np.arange(n)) // n).all()
    key = "uf:" + t.prompt_id
    assert set(key[t.in_rand50 == 1]) == set(sorted(key, key=lambda k: h("rand50", k))[:size])
    assert (t.in_len50 == len50_reference(t[config.LEN50_CELLS], t.in_easy50 == 1, key).astype(int)).all()
    for _, group in t.groupby("len_group"):
        easiest = group.nsmallest((len(group) + 1) // 2, "rank").prompt_id
        assert set(group.prompt_id[group.in_easylen50 == 1]) == set(easiest)
    assert [int(t[column].sum()) for column in IN_COLUMNS] == [size] * 4


def test_table_does_not_depend_on_row_order(fake_table):
    pairs = fake_pairs()
    shuffled = pairs.iloc[np.random.default_rng(2).permutation(len(pairs))]
    pd.testing.assert_frame_equal(subsets.table(shuffled), fake_table)


def test_a_redraw_changes_only_the_random_subsets(monkeypatch, fake_table):
    monkeypatch.setattr(config, "DRAW", 1)
    redrawn = subsets.table(fake_pairs())
    for column in ["in_easy50", "in_easylen50"]:
        assert redrawn[column].equals(fake_table[column])
    for column in ["in_rand50", "in_len50"]:
        assert not redrawn[column].equals(fake_table[column]) and redrawn[column].sum() == fake_table[column].sum()


def test_length_only_cells(monkeypatch):
    monkeypatch.setattr(config, "LEN50_CELLS", ["len_group"])
    t = subsets.table(fake_pairs())
    key = "uf:" + t.prompt_id
    assert (t.in_len50 == len50_reference(t[["len_group"]], t.in_easy50 == 1, key).astype(int)).all()


def test_layout_and_balance_describe_the_table(fake_table):
    t, cells = fake_table, config.LEN50_CELLS
    layout = subsets.layout(t)
    assert layout["n_frame"] == 201 and layout["size"] == 101
    assert layout["length_group_sizes"] == [21] + [20] * 9  # one odd group, as in the real pairs (6,067)
    lows, highs = layout["length_group_total_min"], layout["length_group_total_max"]
    assert all(high <= low for high, low in zip(highs[:-1], lows[1:], strict=True))  # groups do not overlap
    n_cells = len(t[cells].drop_duplicates())
    zero_quota = n_cells - len(t[t.in_easy50 == 1][cells].drop_duplicates())
    assert layout["len50_cells"] == {"variables": cells, "n_cells_nonempty": n_cells, "n_cells_zero_quota": zero_quota}

    arms = subsets.balance(t)
    assert list(arms) == subsets.ARMS and json.loads(json.dumps(arms)) == arms
    for arm, numbers in arms.items():
        assert numbers["n"] == sum(numbers["per_length_group"]) == 101
        assert all(arms[other]["overlap"][arm] == shared for other, shared in numbers["overlap"].items())
    assert arms["easy50"]["ks_total_vs_easy50"] == 0.0
    assert arms["len50"]["per_length_group"] == arms["easy50"]["per_length_group"]


# ----------------------------------------------------------------------------------------------- the real data


def test_settings_are_v1():
    settings = (config.N_GROUPS, config.LEN50_CELLS, config.DRAW)
    assert settings == (10, ["len_group", "longer", "regime"], 0), "rebuild and republish the table, then update this"


@needs_data
def test_real_subsets_match_the_published_table_and_the_summary(ranked, raw_sources):
    t = subsets.table(ranked.assign(regime=ultrafeedback.regime(raw_sources)))
    published = audit_dpo.config.INPUTS["length_subsets"].path.read_bytes()
    assert t.to_csv(index=False, lineterminator="\n").encode("utf-8") == published
    arms = subsets.balance(t)
    assert arms["easy50"]["overlap"] == {"rand50": 15075, "len50": 16873, "easylen50": 26951}
    assert arms["rand50"]["overlap"] == {"easy50": 15075, "len50": 15270, "easylen50": 15093}
    assert arms["len50"]["overlap"] == {"easy50": 16873, "rand50": 15270, "easylen50": 15753}
    easy_groups = [1306, 2047, 2558, 2836, 3073, 3384, 3659, 3741, 3854, 3882]
    assert arms["easy50"]["per_length_group"] == arms["len50"]["per_length_group"] == easy_groups
    assert arms["easylen50"]["per_length_group"] == [3034] * 10
    summary = json.loads(subsets.SUMMARY.read_text(encoding="utf-8"))
    assert summary["arms"] == arms and summary["checks_passed"] == subsets.layout(t)


TABLE = "prompt_id,in_easy50\np1,1\n"
SUMMARY = '{\n "arms": {}\n}\n'


@pytest.fixture
def published(monkeypatch, tmp_path):
    """Pin a published table under tmp_path, put the summary there, and replace the build with a fake."""
    monkeypatch.setattr(audit_dpo.config, "REPO_ROOT", tmp_path)
    pin = audit_dpo.config.Pin(repo="auditdpo/length-subsets", revision=REV, file="t.csv")
    monkeypatch.setattr(audit_dpo.config, "INPUTS", {"length_subsets": pin})
    monkeypatch.setattr(subsets, "SUMMARY", tmp_path / "length_subsets.json")
    monkeypatch.setattr(subsets, "build", lambda: (TABLE, SUMMARY))
    pin.path.parent.mkdir(parents=True)
    return pin.path


def test_a_build_equal_to_the_published_table_writes_the_summary(published, logs):
    published.write_bytes(TABLE.encode())
    subsets.main()
    assert subsets.SUMMARY.read_bytes() == SUMMARY.encode() and "is the published one" in "\n".join(logs())


@pytest.mark.parametrize("text", ["prompt_id,in_easy50\np1,0\n", TABLE.replace("\n", "\r\n")])
def test_a_build_unlike_the_published_table_stops_with_one_line_and_writes_nothing(published, text):
    published.write_bytes(text.encode())
    with pytest.raises(SystemExit, match="differs from the published one") as stop:
        subsets.main()
    assert "\n" not in str(stop.value) and not subsets.SUMMARY.exists()
