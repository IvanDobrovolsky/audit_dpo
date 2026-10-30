import pandas as pd
import pytest

from dpoaudit import frame


def _uf(rows):
    df = pd.DataFrame(rows, columns=["prompt_id", "chosen_text", "rejected_text", "score_chosen", "score_rejected"])
    df["uf_row"] = range(len(df))
    df["instruction"] = "q"
    df["lc"] = df.chosen_text.str.len()
    df["lr"] = df.rejected_text.str.len()
    df["identical_text"] = df.chosen_text == df.rejected_text
    return df


def _setup(n=20):
    rows = [(f"p{i:02d}", f"c{i}", f"r{i}", 8.0, 7.0 if i % 3 else 8.0) for i in range(n)]
    rows += [("dup", "x", "y", 5.0, 4.0), ("dup", "x2", "y2", 5.0, 4.0), ("same", "t", "t", 6.0, 3.0)]
    uf = _uf(rows)
    # learning orders: reverse numeric order of i, two values tied in the middle
    los = {f"p{i:02d}": f"0.{900 - 10 * i}1" for i in range(n)}
    los["p05"] = los["p06"]
    sel = pd.DataFrame({"prompt_id": list(los) + ["dup"], "learning_order": list(los.values()) + ["0.51"]})
    exp = {
        "n_rows_raw": n + 3,
        "n_duplicated_ids": 1,
        "n_duplicated_rows": 2,
        "n_frame": n,
        "n_missing_from_selector": 1,
        "e20": int(0.2 * n),
        "h20": int(0.2 * n),
        "h50": n // 2,
        "strata_expected": None,
    }
    return uf, sel, exp


def test_build_frame_sorting_slices_and_controls():
    uf, sel, exp = _setup()
    fr0 = frame.build_frame(uf, frame.load_selector_df(sel), {**exp, "strata_expected": {}})
    f = fr0.frame
    assert len(f) == 20 and list(f["rank"]) == list(range(20))
    assert list(f.learning_order) == sorted(f.learning_order)  # string order
    # ties broken by prompt_id
    tied = f[f.learning_order == f.learning_order[f.prompt_id == "p05"].iat[0]]
    assert list(tied.prompt_id) == ["p05", "p06"]
    assert (f.slice == "E20").sum() == 4 and (f.slice == "H20").sum() == 4 and f.in_h50.sum() == 10
    assert f.in_census.sum() == 14
    assert fr0.checks["missing_all_identical_text"] and fr0.duplicated_ids == ["dup"]
    assert len(frame.c_null_pool(fr0.dedup)) == 1


def test_boundary_tie_raises():
    uf, sel, exp = _setup()
    f0 = frame.build_frame(uf, frame.load_selector_df(sel), {**exp, "strata_expected": {}}).frame
    # tie the last E20 row with the first MID row
    a, b = f0.prompt_id.iat[3], f0.prompt_id.iat[4]
    sel2 = sel.copy()
    sel2.loc[sel2.prompt_id == b, "learning_order"] = sel2.loc[sel2.prompt_id == a, "learning_order"].iat[0]
    with pytest.raises(AssertionError, match="boundary"):
        frame.build_frame(uf, frame.load_selector_df(sel2), {**exp, "strata_expected": {}})


def test_selector_format_guard():
    with pytest.raises(AssertionError):
        frame.load_selector_df(pd.DataFrame({"prompt_id": ["a"], "learning_order": ["0.50"]}))
    with pytest.raises(AssertionError):
        frame.load_selector_df(pd.DataFrame({"prompt_id": ["a"], "learning_order": ["1e-3"]}))


def test_wrong_counts_raise():
    uf, sel, exp = _setup()
    with pytest.raises(AssertionError):
        frame.build_frame(uf, frame.load_selector_df(sel), {**exp, "n_frame": 19, "strata_expected": {}})
