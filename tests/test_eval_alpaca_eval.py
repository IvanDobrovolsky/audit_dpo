"""Tests of alpaca_eval.py: the prompt, the order rule, the preference, and the raw and LC win rates."""

import json
import math
import platform
import sys

import numpy as np
import pandas as pd
import pytest

import audit_dpo.config
from audit_dpo.eval import alpaca_eval

TEMPLATE = (
    "<|im_start|>system\nJudge.\n<|im_end|>\n"
    "<|im_start|>user\nQ: {instruction}\nm: {output_1}\nM: {output_2}\n<|im_end|>"
)


def test_each_placeholder_is_filled_once_in_order():
    values = {"instruction": "say {output_1}", "output_1": "one", "output_2": "two"}
    # as in AlpacaEval, an instruction holding a later placeholder's name is filled too, and the slot then keeps its own
    assert alpaca_eval.filled("{instruction} | {output_1} | {output_2}", values) == "say one | {output_1} | two"


def test_a_chatml_prompt_becomes_stripped_messages():
    prompt = "\n" + alpaca_eval.filled(TEMPLATE, {"instruction": " q ", "output_1": "a", "output_2": "b"}) + "\n"
    assert alpaca_eval.chatml(prompt) == [
        {"role": "system", "content": "Judge."},
        {"role": "user", "content": "Q:  q \nm: a\nM: b"},
    ]


def test_the_reply_is_m_unless_the_swap_rule_puts_it_first():
    kept, swapped = (
        next(f"q{i}" for i in range(99) if alpaca_eval.switched(f"q{i}") is flag) for flag in (False, True)
    )
    assert alpaca_eval.messages(TEMPLATE, kept, "ref", "reply")[1]["content"].endswith("m: ref\nM: reply")
    assert alpaca_eval.messages(TEMPLATE, swapped, "ref", "reply")[1]["content"].endswith("m: reply\nM: ref")
    assert (
        alpaca_eval.switched(kept) is False and alpaca_eval.switched(swapped) is True
    )  # the same instruction, the same order


def top(*pairs):
    """Return a reply's logprobs whose one token has these (token, logprob) pairs as its top logprobs."""
    return {"content": [{"token": pairs[0][0], "top_logprobs": [{"token": t, "logprob": lp} for t, lp in pairs]}]}


@pytest.mark.parametrize(
    "logprobs,expected",
    [
        (top(("m", -0.1), ("M", -2.5), ("Both", -9)), (-0.1, -2.5)),
        (top(("M", -0.01), (" m", -5)), (-math.inf, -0.01)),  # only the exact tokens count
        (top(("The", -0.1)), None),
        (None, None),
        ({"content": []}, None),
        ({"content": top(("m", -0.1))["content"] * 2}, None),  # a reply of two tokens is no preference
    ],
)
def test_the_logprobs_of_m_and_m_are_read_exactly(logprobs, expected):
    assert alpaca_eval.token_logprobs(logprobs) == expected


def test_the_preference_is_one_plus_the_chance_the_reply_wins():
    lp = (math.log(0.75), math.log(0.25))  # m at 0.75
    assert alpaca_eval.preference(lp, is_switched=False) == pytest.approx(
        1.25
    )  # m is the reference: the reply wins at 0.25
    assert alpaca_eval.preference(lp, is_switched=True) == pytest.approx(1.75)  # m is the reply
    assert alpaca_eval.preference((-math.inf, -0.3), is_switched=False) == 2.0


def test_the_win_rates_count_a_tie_as_half_and_skip_a_missing_preference():
    rates = alpaca_eval.win_rates(pd.Series([2.0, 1.0, 1.5, 1.8, np.nan]))
    assert rates["win_rate"] == pytest.approx(100 * (1 + 0 + 0.5 + 0.8) / 4)
    assert rates["discrete_win_rate"] == pytest.approx(100 * (1 + 0 + 0.5 + 1) / 4)
    assert (rates["n_wins"], rates["n_wins_base"], rates["n_draws"], rates["n_total"]) == (2, 1, 1, 4)


def fake_gamed(n=40):
    """Return a small df_gamed: two gamed baselines answering n instructions of a known difficulty."""
    rng = np.random.default_rng(0)
    rows = [
        {"model": model, "index": i, "preference": rng.uniform(0, 1), "std_delta_len": rng.normal()}
        | {"instruction_difficulty": i / n - 0.5, "not_gamed_baseline": False}
        for model in ("verbose", "concise")
        for i in range(n)
    ]
    return pd.DataFrame(rows)


def rows(preferences, n=40):
    """Return one model's rows for the n instructions, the reply always 100 characters shorter than the reference."""
    return pd.DataFrame(
        {
            "alpaca_index": range(n),
            "preference": preferences,
            "reference_chars": 2000,
            "reply_chars": range(1000, 1000 + n),
        }
    )


def test_the_lc_win_rate_follows_the_preferences_and_ignores_a_missing_one():
    worse, better = (alpaca_eval.lc_win_rate(rows([p] * 40), fake_gamed())[0] for p in (1.1, 1.9))
    assert 0 < worse < 50 < better < 100
    missing = rows([1.9] * 39 + [np.nan])
    assert alpaca_eval.lc_win_rate(missing, fake_gamed())[0] == pytest.approx(better, abs=5)


AE_INPUTS = ("alpaca_eval_reference", "alpaca_eval_gamed")


def golden():
    """Return AlpacaEval's published judgments of Qwen1.5-1.8B-Chat, or skip if they are not downloaded."""
    pins = [audit_dpo.config.RAW_INPUTS["alpaca_eval_check"], *(audit_dpo.config.INPUTS[n] for n in AE_INPUTS)]
    if not all(pin.path.exists() for pin in pins):
        pytest.skip("AlpacaEval's files not downloaded (make data)")
    return pd.DataFrame(json.loads(pins[0].path.read_text(encoding="utf-8")))


# AlpacaEval's leaderboard row for Qwen1.5-1.8B-Chat: src/alpaca_eval/leaderboards/data_AlpacaEval_2/
# weighted_alpaca_eval_gpt4_turbo_leaderboard.csv, line 223, at the pinned commit.
LEADERBOARD = {
    "win_rate": 3.70555681579365,
    "standard_error": 0.5811750995496215,
    "discrete_win_rate": 3.544776119402985,
}
LEADERBOARD_LC = 2.588498849185137


def test_our_rules_reproduce_each_published_preference():
    judged = golden()
    scored = judged[judged.raw_completion.map(lambda r: isinstance(r, dict))]
    ours = [
        alpaca_eval.preference(
            alpaca_eval.token_logprobs(r.raw_completion["logprobs"]),
            alpaca_eval.switched(r.instruction),
        )
        for r in scored.itertuples()
    ]
    assert len(ours) == 801 and np.allclose(ours, scored.preference, rtol=0, atol=1e-10)  # published to 10 places
    assert (judged.output_1 == judged.output_2).sum() == 3 and judged.preference.isna().sum() == 1  # the other 4 rows


def test_the_pinned_reference_answers_are_the_ones_judged_against_in_order():
    judged = golden()  # skips without the files
    reference = pd.read_json(audit_dpo.config.INPUTS["alpaca_eval_reference"].path)
    assert reference.instruction.tolist() == judged.instruction.tolist()
    assert reference.output.tolist() == judged.output_1.tolist() and set(reference.generator) == {"gpt4_1106_preview"}


def test_our_win_rates_match_the_leaderboard():
    rates = alpaca_eval.win_rates(golden().preference)
    assert {k: rates[k] for k in LEADERBOARD} == pytest.approx(LEADERBOARD, abs=1e-9)
    assert (rates["n_wins"], rates["n_wins_base"], rates["n_draws"], rates["n_total"]) == (27, 774, 3, 804)


def test_our_lc_win_rate_matches_the_leaderboard():
    judged = golden()
    rows = pd.DataFrame(
        {
            "alpaca_index": range(len(judged)),
            "preference": judged.preference,
            "reference_chars": judged.output_1.str.len(),
            "reply_chars": judged.output_2.str.len(),
        }
    )
    gamed = pd.read_csv(audit_dpo.config.INPUTS["alpaca_eval_gamed"].path)
    lc, _, c = alpaca_eval.lc_win_rate(rows, gamed)
    where = f"{sys.platform}-{platform.machine()}, numpy {np.__version__}"
    assert lc == pytest.approx(LEADERBOARD_LC, abs=1e-8) and c == 1e4, f"GroupKFold's tie order on {where}"
    assert alpaca_eval.lc_win_rate(rows, gamed, c)[0] == lc  # the fixed-C fit is the CV fit's last refit


def test_a_fit_at_the_chosen_c_gives_the_cross_validated_lc():
    mine, gamed = rows(np.linspace(1.05, 1.95, 40)), fake_gamed()
    lc, se, c = alpaca_eval.lc_win_rate(mine, gamed)
    assert alpaca_eval.lc_win_rate(mine, gamed, c) == (lc, se, c)
    assert alpaca_eval.lc_win_rate(mine, gamed, 1e-4)[0] == pytest.approx(50)  # every weight shrunk to 0


def test_the_difficulty_is_looked_up_by_instruction_whatever_the_gamed_rows_order():
    gamed = fake_gamed()
    shuffled = gamed.sample(frac=1, random_state=0).reset_index(drop=True)
    mine = rows([1.5] * 40).iloc[[3, 3, 0]]
    assert alpaca_eval.ours(mine, shuffled).instruction_difficulty.tolist() == [3 / 40 - 0.5] * 2 + [-0.5]


def test_an_identical_reply_is_a_tie_with_no_judge_call():
    assert alpaca_eval.unjudged("Yes.", "Yes.") == 1.5 and alpaca_eval.unjudged("Yes.", "Yes") is None
    judged = golden()
    same = judged[judged.output_1 == judged.output_2]
    assert same.preference.tolist() == [1.5, 1.5, 1.5] and same.raw_completion.isna().all()
    assert [alpaca_eval.unjudged(r.output_1, r.output_2) for r in same.itertuples()] == [1.5, 1.5, 1.5]


def test_the_pinned_judge_prompt_becomes_a_system_and_a_user_message():
    golden()
    template = audit_dpo.config.RAW_INPUTS["alpaca_eval_prompt"].path.read_text(encoding="utf-8")
    assert [template.count("{" + n + "}") for n in ("instruction", "output_1", "output_2")] == [1, 1, 1]
    sent = alpaca_eval.messages(template, "Name a colour.", "Blue.", "Red.")
    assert [m["role"] for m in sent] == ["system", "user"] and sent[1]["content"].endswith("## Best Model Identifier")


def test_the_tie_order_is_numpy_s_introsort():
    # aquicksort_ on 20 equal keys: one partition about index 9, then insertion sorts that move nothing.
    assert alpaca_eval.tie_order(20).tolist() == [0, *range(17, 0, -1), 18, 19]
    assert alpaca_eval.tie_order(16).tolist() == list(range(16))
    if platform.machine() in ("arm64", "aarch64"):  # where numpy's own argsort runs this introsort
        assert all((alpaca_eval.tie_order(n) == np.argsort(np.full(n, 2))).all() for n in range(1, 2000))


def test_the_folds_are_group_k_fold_s_with_introsort_ties(monkeypatch):
    from sklearn.model_selection import GroupKFold, _split

    monkeypatch.setattr(_split.np, "argsort", lambda a, *args, **kw: alpaca_eval.tie_order(len(a)))  # all ties
    groups = np.tile(np.arange(803), 2)
    theirs = list(GroupKFold(n_splits=5).split(np.zeros(len(groups)), groups=groups))
    ours = alpaca_eval.group_folds(803)
    assert all((a == c).all() and (b == d).all() for (a, b), (c, d) in zip(ours, theirs, strict=True))
