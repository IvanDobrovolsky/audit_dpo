import pandas as pd
import pytest

from audit_dpo import frame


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
    # learning_order falls as i rises; p05 and p06 tie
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
        "strata_expected": {},
    }
    return uf, sel, exp


def test_build_frame_sorting_slices_and_controls():
    uf, sel, exp = _setup()
    fr0 = frame.build_frame(uf, frame.load_selector_df(sel), exp)
    f = fr0.frame
    assert len(f) == 20 and list(f["rank"]) == list(range(20))
    assert list(f.learning_order) == sorted(f.learning_order)
    tied = f[f.learning_order == f.learning_order[f.prompt_id == "p05"].iat[0]]
    assert list(tied.prompt_id) == ["p05", "p06"]  # ties broken by prompt_id
    backwards = frame.build_frame(uf.iloc[::-1].reset_index(drop=True), frame.load_selector_df(sel), exp).frame
    assert list(backwards.prompt_id) == list(f.prompt_id)
    assert (f.slice == "E20").sum() == 4 and (f.slice == "H20").sum() == 4 and f.in_h50.sum() == 10
    assert f.in_census.sum() == 14
    assert fr0.checks["missing_all_identical_text"] and fr0.duplicated_ids == ["dup"]


def test_build_frame_refuses_bad_input():
    uf, sel, exp = _setup()
    f0 = frame.build_frame(uf, frame.load_selector_df(sel), exp).frame
    # tie the last E20 row with the first middle row
    a, b = f0.prompt_id.iat[3], f0.prompt_id.iat[4]
    tied = sel.copy()
    tied.loc[tied.prompt_id == b, "learning_order"] = tied.loc[tied.prompt_id == a, "learning_order"].iat[0]
    with pytest.raises(AssertionError, match="boundary"):
        frame.build_frame(uf, frame.load_selector_df(tied), exp)
    with pytest.raises(AssertionError):
        frame.build_frame(uf, frame.load_selector_df(sel), {**exp, "n_frame": 19})
    # string order equals decimal order only for 0.<digits> without a trailing zero
    for lo in ("0.50", "1e-3"):
        with pytest.raises(AssertionError):
            frame.load_selector_df(pd.DataFrame({"prompt_id": ["a"], "learning_order": [lo]}))
