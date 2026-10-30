import pandas as pd

from dpoaudit import battery, families


def test_family_map():
    f = families.family_of
    assert f("Llama-3.1-Tulu-3-70B") == "meta" and f("Llama-3.1-8B-Instruct/human") == "meta"
    assert f("Mistral-7B-Instruct-v0.3") == "mistral" and f("dolphin-2.0-mistral-7b") == "mistral"
    assert f("claude-3-5-sonnet-20241022/human") == "anthropic"
    assert f("gpt-4o-2024-08-06") == "openai" and f("Qwen2.5-Math-7B-Instruct") == "qwen"
    assert f("deepseek-math-7b-rl") == "deepseek" and f("human") == "human" and f("mystery") == "other"
    assert families.split_model("gpt-4o/human") == ("gpt-4o", True)
    assert families.own_family_flags(["meta", "qwen"]) == {"own_J1": False, "own_J2": False, "own_J3": True}


def _hs3(rows):
    recs = []
    for i, (dom, ctx, ov, ind, r1, r2) in enumerate(rows):
        recs.append(
            {
                "hs3_row": i,
                "domain": dom,
                "language": "english",
                "context": ctx,
                "response1": r1,
                "response2": r2,
                "overall_preference": ov,
                "individual_scores": ind,
                "key": battery.hs3_key(ctx, r1, r2),
            }
        )
    return pd.DataFrame(recs)


U = [{"role": "user", "content": "q"}]


def test_hs3_pools_and_sign_convention():
    df = _hs3(
        [
            ("general", U, -1, [-1, -1, -1], "one", "two"),  # slight, response1 preferred
            ("general", U, 1, [1, 2, 1], "a", "b"),  # slight, response2 preferred
            ("general", U, 1, [1, -1, 1], "c", "d"),  # mixed signs: not slight
            ("general", U, 0, [-1, 1, 1], "e", "f"),  # split tie substitute
            ("general", U, -1, [-1, -1, -1], "one", "two"),  # exact duplicate of row 0
            ("stem", U, -1, [-1, -1], "g", "h"),  # other domain
            (
                "general",
                U + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}],
                1,
                [1],
                "i",
                "j",
            ),
        ]
    )
    p = battery.hs3_pools(df)
    assert len(p.population) == 4 and p.duplicate_rows_dropped == 1 and p.conflicting_label_rows_dropped == 0
    assert sorted(p.slight.hs3_row) == [0, 1] and len(p.tie) == 0 and list(p.tie_split.hs3_row) == [3]
    a = battery.hs3_slight_pair(p.slight[p.slight.hs3_row == 0].iloc[0])
    b = battery.hs3_slight_pair(p.slight[p.slight.hs3_row == 1].iloc[0])
    assert (a["reference"], a["other"]) == ("one", "two") and (b["reference"], b["other"]) == ("b", "a")


def test_hs3_conflicting_duplicates_dropped():
    df = _hs3([("general", U, -1, [-1], "x", "y"), ("general", U, 1, [1], "x", "y")])
    p = battery.hs3_pools(df)
    assert len(p.population) == 0 and p.conflicting_label_rows_dropped == 2


def test_hs3_key_depends_on_all_content():
    k = battery.hs3_key(U, "a", "b")
    assert (
        k.startswith("hs3:")
        and k != battery.hs3_key(U, "b", "a")
        and k != battery.hs3_key([{"role": "user", "content": "q2"}], "a", "b")
    )
