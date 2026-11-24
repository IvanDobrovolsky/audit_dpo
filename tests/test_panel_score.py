import numpy as np
import pandas as pd
import pytest

from audit_dpo import panel_score as S

JUDGES = ["claude", "gemini", "llama33"]


def test_letters_are_coded_against_the_uf_label():
    letters = pd.Series(["A", "B", "A", "B", None])
    orders = pd.Series(["o1", "o1", "o2", "o2", "o1"])
    assert list(S.code_verdicts(letters, orders)) == ["C", "R", "R", "C", "X"]


def test_classes():
    cases = [
        (["R"] * 6, "Reversed"),
        (["C"] * 6, "Confirmed"),
        (["C", "R"] * 3, "Contested"),  # every judge follows the slot
        (["R", "R", "R", "R", "C", "C"], "Contested"),  # one judge disagrees
        (["R"] * 5 + ["C"], "Contested"),
        (["R"] * 5 + ["X"], "Missing"),  # one invalid verdict is enough
    ]
    df = pd.DataFrame([codes for codes, _ in cases], columns=S.verdict_columns(JUDGES))
    assert list(S.classify(df).status) == [status for _, status in cases]


def pair_rows():
    """Six H50 pairs and four E20 pairs with known classes."""
    spec = [
        ("H50", False, "R"),
        ("H50", False, "R"),
        ("H50", True, "R"),  # a tie the panel reverses
        ("H50", False, "C"),
        ("H50", False, "mix"),
        ("H50", False, "X"),  # five R and one X: Missing, could be Reversed
        ("E20", False, "R"),
        ("E20", False, "C"),
        ("E20", False, "C"),
        ("E20", True, "C"),
    ]
    items, verdicts = [], []
    for i, (part, tie, kind) in enumerate(spec):
        key = f"uf:p{i}"
        items.append(
            {
                "item_key": key,
                "prompt_id": f"p{i}",
                "uf_row": i,
                "part": part,
                "tie": tie,
                "score_chosen": 8.0,
                "score_rejected": 8.0 if tie else 8.0 - 1.5 * (i % 4 + 1) / 2,
                "lc": 10,
                "lr": 20 + i,
                "source": "flan" if i % 2 else "sharegpt",
                "regime": "task" if i % 2 else "chat",
                "aspects_chosen": 3.0 if i < 3 else 4.0,
                "aspects_rejected": np.nan if i == 9 else 3.5,
            }
        )
        for j in JUDGES:
            for o in ("o1", "o2"):
                v = {"mix": "C" if o == "o1" else "R"}.get(kind, kind)
                if kind == "X" and j == "gemini" and o == "o2":
                    v = "X"
                elif kind == "X":
                    v = "R"
                verdicts.append(
                    {"item_key": key, "judge": j, "order": o, "prompt_id": "pairwise_main", "replicate": 1, "v": v}
                )
    return pd.DataFrame(items), pd.DataFrame(verdicts)


@pytest.mark.parametrize("flip_ties,want", [(True, ["p0", "p1", "p2"]), (False, ["p0", "p1"])])
def test_flip_list_follows_the_tie_setting(flip_ties, want):
    items, verdicts = pair_rows()
    verdicts.loc[verdicts.item_key == "uf:p9", "v"] = "R"  # an E20 tie the panel reverses
    pairs = S.pair_table(items, verdicts, JUDGES, flip_ties)
    assert list(S.flips(pairs).prompt_id) == want  # never an E20 reversal
    t = S.reversed_ties(pairs)
    assert list(t.prompt_id) == ["p2"] and list(t.flip) == [flip_ties]


def test_pair_table_and_q1():
    items, verdicts = pair_rows()
    pairs = S.pair_table(items, verdicts, JUDGES, True)
    assert list(pairs.status) == ["Reversed", "Reversed", "Reversed", "Confirmed", "Contested", "Missing"] + [
        "Reversed",
        "Confirmed",
        "Confirmed",
        "Confirmed",
    ]
    q1 = S.q1_table(pairs, ["H50", "E20"])
    h50 = q1["parts"]["H50"]
    assert h50["pairs"] == {"all": 6, "nontie": 5, "ties": 1}
    assert {c: h50["all"][c]["k"] for c in S.CLASSES} == {"Reversed": 3, "Confirmed": 1, "Contested": 1, "Missing": 1}
    assert {c: h50["nontie"][c]["k"] for c in S.CLASSES} == {
        "Reversed": 2,
        "Confirmed": 1,
        "Contested": 1,
        "Missing": 1,
    }
    assert h50["ties"]["Reversed"]["k"] == 1
    assert h50["all"][S.NOT_UNANIMOUS]["k"] == 2  # Contested plus Missing
    # the Missing pair has five R and one X, so it could be Reversed but not Confirmed
    b = h50["all"]["reversed_bounds"]
    assert (
        b["missing_could_be_reversed"] == 1
        and b["lower"] == pytest.approx(3 / 6)
        and b["upper"] == pytest.approx(4 / 6)
    )
    assert h50["all"]["confirmed_bounds"]["missing_could_be_confirmed"] == 0
    d = q1["reversal_difference"]["all"]
    assert d["diff"] == pytest.approx(3 / 6 - 1 / 4) and d["lo"] < d["diff"] < d["hi"]
    assert d["bounds_for_missing"] == {"lower": pytest.approx(3 / 6 - 1 / 4), "upper": pytest.approx(4 / 6 - 1 / 4)}
    assert q1["reversal_difference"]["nontie"]["diff"] == pytest.approx(2 / 5 - 1 / 3)
    unanswered = S.pair_table(items, verdicts[verdicts.item_key != "uf:p0"], JUDGES, True)
    assert unanswered.set_index("item_key").status["uf:p0"] == "Missing"


def test_gap_below_the_first_bin_edge_gets_the_lowest_interval():
    items, verdicts = pair_rows()
    pairs = S.pair_table(items, verdicts, JUDGES, True)
    assert S.split_levels(pairs, [1, 2, 4]).gap.iat[0] == "(0, 1]"  # gap 0.75
    t = S.splits_table(pairs, ["H50"], [1, 2, 4])
    assert t[t.split == "gap"].pairs.sum() == 6


def test_length_baseline_reports_each_share_once():
    items, verdicts = pair_rows()
    lb = S.length_baseline(S.pair_table(items, verdicts, JUDGES, True), JUDGES)
    assert set(lb) == {
        "pairs",
        "reversed_rejected_longer",
        "base_rejected_longer",
        "confirmed_chosen_longer",
        "base_chosen_longer",
        "per_judge",
    }


def test_length_baseline_and_agreement():
    items, verdicts = pair_rows()
    pairs = S.pair_table(items, verdicts, JUDGES, True)
    lb = S.length_baseline(pairs[pairs.part == "H50"], JUDGES)
    # every pair has the UF-rejected response longer; ties are left out
    assert lb["pairs"] == 5 and lb["base_rejected_longer"]["p"] == 1.0
    assert lb["reversed_rejected_longer"]["k"] == 2 and lb["base_chosen_longer"]["p"] == 0.0
    ag = S.judge_agreement(pairs, JUDGES)
    assert ag["per_judge"]["claude"]["order_consistency"]["n"] == 10
    assert ag["per_judge"]["gemini"]["order_consistency"]["n"] == 9  # the X pair is not valid in both orders
    assert ag["per_judge"]["claude"]["same_letter_A"]["k"] == 1  # the mixed pair: A in both orders
    assert "the 3 judges" in ag["three_judges"]["coding"]
    assert list(S.order_consistent(pairs, "gemini")[[0, 4, 5]]) == ["R", "X", "X"]


@pytest.mark.parametrize("flip_ties,pool", [(False, ["p0", "p1"]), (True, ["p0", "p1", "p2"])])
def test_wording_draw_takes_flip_eligible_pairs_per_class(flip_ties, pool):
    items, verdicts = pair_rows()
    pairs = S.pair_table(items, verdicts, JUDGES, flip_ties)
    drawn, record = S.draw_wording(pairs, {"Reversed": 5, "Confirmed": 1, "Contested": 1}, "wording-check", flip_ties)
    assert sorted(drawn.prompt_id) == sorted([*pool, "p3", "p4"])
    assert record["Reversed"] == {
        "purpose": "wording-check-Reversed",
        "pool": len(pool),
        "requested": 5,
        "drawn": len(pool),
    }
    with pytest.raises(ValueError):
        S.draw_wording(pairs, {"Missing": 1}, "w", flip_ties)


def test_wording_table_pairs_each_rewording_with_the_rerun():
    items, verdicts = pair_rows()
    pairs = S.pair_table(items, verdicts, JUDGES, True)
    sample = pairs[pairs.status.isin(["Reversed", "Confirmed", "Contested"])].rename(
        columns={"status": "census_status"}
    )
    runs = {"rerun": ("pairwise_main", 2), "reword_1": ("reword_1", 1)}
    w = verdicts.copy()
    rerun = w.assign(replicate=2)
    rew = w.assign(prompt_id="reword_1")
    rew.loc[(rew.item_key == "uf:p0") & (rew.judge == "claude"), "v"] = "C"  # one Reversed pair loses its class
    table = S.wording_table(sample, pd.concat([rerun, rew]), verdicts, JUDGES, runs)
    rev = table["classes"]["Reversed"]
    assert rev["n"] == 4 and rev["runs"]["rerun"]["keeps_class"]["p"] == 1.0
    assert rev["runs"]["reword_1"]["keeps_class"]["k"] == 3
    v = rev["vs_rerun"]["reword_1"]
    assert v["table"] == {"both": 3, "first_only": 0, "second_only": 1, "neither": 0}
    assert v["diff"] == pytest.approx(-0.25) and v["lo"] < -0.25 < v["hi"] and v["mcnemar_exact_p"] == 1.0
    assert "krippendorff_alpha" not in rev["agreement"]["census~rerun"]  # prevalence-bound within a class
    assert table["classes"]["all"]["agreement"]["census~rerun"]["krippendorff_alpha"]["value"] == pytest.approx(1.0)
    assert set(table["groups"]) == {"census~rerun", "census~reword_1", "rerun~rewordings"}
