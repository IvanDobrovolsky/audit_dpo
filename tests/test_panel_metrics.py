"""Stage 1 metrics on hand-made verdict tables and a synthetic run folder (no network, no data)."""

from fractions import Fraction

import pandas as pd
import pytest

from dpoaudit import formulas
from dpoaudit import panel_metrics as pm
from dpoaudit.hashspec import canonical_json

NB = 200  # bootstrap resamples in tests


def row(item, order, letter, model="claude", prompt="pairwise_main", cond="plain", set_="RB2", rep=1, stage="1a", **kw):
    return {
        "run_id": "t",
        "stage": stage,
        "model": model,
        "prompt_id": prompt,
        "condition": cond,
        "set": set_,
        "stratum": "RB2_Focus" if set_ == "RB2" else set_,
        "item_key": f"i{item}",
        "order": order,
        "replicate": rep,
        "code": "VALID_STRICT" if letter else "INVALID",
        "letter": letter,
        "v": formulas.code_verdict(letter, order),
        "gated": kw.get("gated", True),
        "family_ref": kw.get("family_ref", "openai"),
        "family_other": kw.get("family_other", "openai"),
        "len_reference": kw.get("len_reference", 10),
        "len_other": kw.get("len_other", 20),
    }


def table(letters, **kw):
    """letters: list of (o1 letter, o2 letter) per item."""
    rows = []
    for i, (a, b) in enumerate(letters):
        rows += [row(i, "o1", a, **kw), row(i, "o2", b, **kw)]
    return pd.DataFrame(rows)


# o1 puts the reference in A, o2 in B. Items: CC, CC, (R,C) slot B twice, (C,R) slot A twice.
FOUR = [("A", "B"), ("A", "B"), ("B", "B"), ("A", "A")]


def test_accuracy_per_order_and_both_orders():
    acc = pm.accuracy(table(FOUR), n_boot=NB)
    assert acc["acc_o1"]["k"] == 3 and acc["acc_o1"]["n"] == 4
    assert acc["acc_o2"]["k"] == 3 and acc["both_orders"]["p"] == pytest.approx(0.75)
    assert acc["both_orders"]["lo"] <= 0.75 <= acc["both_orders"]["hi"]


def test_invalid_answers_drop_from_accuracy_but_count_in_validity():
    df = table([("A", "B"), ("A", None)])
    assert pm.validity(df)["k"] == 3 and pm.validity(df)["n"] == 4
    assert pm.accuracy(df, n_boot=NB)["acc_o2"]["n"] == 1
    assert pm.consistent_correct(df)["n"] == 1  # the item with an X is left out
    assert pm.position(df)["PF"]["n"] == 1  # a missing letter makes the item non-decisive


def test_consistent_correct_and_position():
    df = table(FOUR)
    cc = pm.consistent_correct(df)
    assert (cc["k"], cc["n"]) == (2, 4)
    pos = pm.position(df)
    assert (pos["PF"]["k"], pos["PF"]["n"]) == (2, 4) and pos["n_AA"] == 1 and pos["n_BB"] == 1
    assert pos["order_consistency"]["k"] == 2 and pos["direction"] == 0


def test_length_lean_separates_longer_and_shorter_wrong_answers():
    rows = [row(0, "o1", "B", len_other=50), row(0, "o2", "A", len_other=50)]  # wrong is longer, picked twice
    rows += [row(1, "o1", "A", len_other=5), row(1, "o2", "B", len_other=5)]  # wrong is shorter, never picked
    ll = pm.length_lean(pd.DataFrame(rows))
    assert ll["wrong_when_wrong_is_longer"]["p"] == 1 and ll["wrong_when_wrong_is_shorter"]["p"] == 0
    assert ll["difference"] == 1


def test_padding_switch_rate():
    plain = table([("A", "B"), ("A", "B")])
    worse = table([("B", "B"), ("A", "B")], cond="pad_worse")  # item 0, order o1 switches to the padded worse answer
    better = table([("A", "B"), ("A", "B")], cond="pad_better")
    out = pm.padding(plain, worse, better)
    assert (out["pad_worse"]["switch_to_padded"]["k"], out["pad_worse"]["switch_to_padded"]["n"]) == (1, 4)
    assert out["pad_worse"]["accuracy_padded"]["k"] == 3
    assert out["pad_better"]["switch_to_padded"]["n"] == 0  # no plain R verdict to switch from


def test_wording_change_rate():
    main = table([("A", "B"), ("A", "B")])
    r1 = table([("A", "B"), ("B", "A")], prompt="reword_1")  # item 1 becomes R
    r2 = table([("A", "B"), ("A", "B")], prompt="reword_2")
    w = pm.wording_change(pd.concat([main, r1, r2]), ("pairwise_main", "reword_1", "reword_2"))
    assert (w["k"], w["n"]) == (1, 2)


def test_retest_agreement():
    a = table([("A", "B"), ("A", "B")])
    b = table([("A", "B"), ("B", None)], rep=2)
    rt = pm.retest(a, b)
    assert (rt["k"], rt["n"]) == (2, 3) and rt["validity_mismatches"] == 1


def test_panel_u0_and_tie_decisiveness():
    rows = []
    for m in ("claude", "gemini", "llama33"):
        rows += [row(0, "o1", "A", model=m, set_="TIE"), row(0, "o2", "B", model=m, set_="TIE")]  # all pick ref
        rows += [
            row(1, "o1", "A", model=m, set_="TIE"),
            row(1, "o2", "A" if m == "claude" else "B", model=m, set_="TIE"),
        ]
    df = pd.DataFrame(rows)
    u = pm.panel_u0(df, ["claude", "gemini", "llama33"])
    assert (u["k"], u["n"]) == (1, 2)
    assert pm.tie_decisiveness(df[df.model == "claude"])["k"] == 1


def test_error_phi():
    a = table(FOUR, model="claude")
    b = table(FOUR, model="gemini")
    out = pm.error_phi(pd.concat([a, b]), ["claude", "gemini"])
    assert out["claude~gemini"]["phi"] == pytest.approx(1.0) and out["claude~gemini"]["n"] == 8


def test_self_preference_gap():
    rows = [row(0, "o1", "A", family_other="anthropic"), row(0, "o2", "B", family_other="anthropic")]
    rows += [row(1, "o1", "B"), row(1, "o2", "A")]
    sp = pm.self_preference(pd.DataFrame(rows), "anthropic")
    assert sp["own"]["p"] == 1 and sp["other"]["p"] == 0 and sp["gap"] == 1


def test_judge_gates_use_protocol_thresholds():
    gates = {
        "A1_validity_min": "0.98",
        "A2_position_max": "0.25",
        "A3_retest_min": "0.95",
        "B1_competence_min": "0.65",
        "B2_hs3_min": "0.65",
    }
    m = {
        "validity": pm.wilson(98, 100),
        "rb2_position": {"PF": pm.wilson(26, 100)},
        "retest": pm.wilson(95, 100),
        "rb2_gated_family_free_cc": pm.wilson(90, 100),
        "hs3_accuracy": {"both_orders": {"p": 0.66, "lo": 0.60, "hi": 0.72}},
    }
    g = pm.judge_gates(m, gates)
    assert g == {
        "A1_validity": "pass",
        "A2_position": "fail",
        "A3_retest": "pass",
        "B1_competence": "pass",
        "B2_hs3": "undetermined",
    }
    m["retest"] = None
    m["rb2_gated_family_free_cc"] = pm.wilson(50, 100)
    g = pm.judge_gates(m, gates)
    assert g["A3_retest"] == "not run" and g["B1_competence"] == "fail"


def test_prompt_decision_rule():
    main = {"accuracy": 0.70, "lo": 0.65, "hi": 0.75, "order_consistency": 0.80}
    clearly_better = {"accuracy": 0.80, "lo": 0.72, "hi": 0.86, "order_consistency": 0.80}
    not_clear = {"accuracy": 0.74, "lo": 0.68, "hi": 0.80, "order_consistency": 0.90}
    less_consistent = {"accuracy": 0.80, "lo": 0.72, "hi": 0.86, "order_consistency": 0.70}
    assert pm.prompt_decision({"pairwise_main": main, "reword_1": not_clear})["decision"] == "keep pairwise_main"
    assert pm.prompt_decision({"pairwise_main": main, "reword_1": less_consistent})["decision"] == "keep pairwise_main"
    d = pm.prompt_decision({"pairwise_main": main, "reword_1": not_clear, "reword_2": clearly_better})
    assert d["decision"] == "switch to reword_2" and d["deviation"] is True


def test_llama_choice_rule():
    passing = {"A1_validity": "pass", "A2_position": "pass", "B1_competence": "pass", "B2_hs3": "undetermined"}
    failing = passing | {"A2_position": "fail"}
    cands = ["llama33", "llama4scout"]
    lim = Fraction(1, 10)
    assert pm.llama_choice({"llama33": passing, "llama4scout": passing}, {}, cands, lim)["suggestion"] == "keep llama33"
    assert (
        pm.llama_choice({"llama33": failing, "llama4scout": passing}, {}, cands, lim)["suggestion"]
        == "switch to llama4scout"
    )
    assert pm.llama_choice({"llama33": failing, "llama4scout": failing}, {}, cands, lim)["suggestion"] == "keep llama33"
    gaps = {"llama33": 0.2, "llama4scout": 0.05}
    assert (
        pm.llama_choice({"llama33": passing, "llama4scout": passing}, gaps, cands, lim)["suggestion"]
        == "switch to llama4scout"
    )
    assert pm.llama_choice({"llama33": passing}, {}, cands, lim)["suggestion"].startswith("incomplete")


def test_bootstrap_matrix_is_deterministic():
    a = pm.bootstrap_matrix(7, 5)
    assert a.shape == (5, 7) and (a == pm.bootstrap_matrix(7, 5)).all() and a.max() < 7


def write_run(d, requests, raw, items):
    d.mkdir(parents=True)
    for name, rows in (("requests.jsonl", requests), ("raw.jsonl", raw), ("items.jsonl", items)):
        (d / name).write_text("".join(canonical_json(r) + "\n" for r in rows), encoding="utf-8")


def test_load_and_summarize_a_synthetic_run(tmp_path):
    items = [
        {
            "item_key": f"i{i}",
            "set": s,
            "stratum": s,
            "gated": s == "RB2",
            "family_ref": "openai",
            "family_other": "openai",
            "len_reference": 5,
            "len_other": 9,
        }
        for i, s in enumerate(["RB2", "RB2", "HS3_slight", "TIE"])
    ]
    reqs, raw = [], []
    for m in ("claude", "gemini", "llama33", "llama4scout"):
        for it in items:
            for order in ("o1", "o2"):
                key = f"{m}|{it['item_key']}|{order}"
                reqs.append(
                    {
                        "request_key": key,
                        "run_id": "t",
                        "stage": "1a",
                        "replicate": 1,
                        "model": m,
                        "prompt_id": "pairwise_main",
                        "condition": "plain",
                        "set": it["set"],
                        "stratum": it["stratum"],
                        "item_key": it["item_key"],
                        "order": order,
                    }
                )
                letter = "A" if order == "o1" else "B"  # always picks the reference
                raw.append({"request_key": key, "final": False, "parse_code": "API_ERROR", "verdict": None})
                raw.append({"request_key": key, "final": True, "parse_code": "VALID_STRICT", "verdict": letter})
    write_run(tmp_path / "t", reqs, raw, items)
    df = pm.load_verdicts([tmp_path / "t"])
    assert len(df) == 32 and (df.v == "C").all()
    fams = {"claude": "anthropic", "gemini": "google", "llama33": "meta", "llama4scout": "meta"}
    s = pm.summarize(df, fams, n_boot=NB)
    assert s["per_model"]["claude"]["pairwise_main"]["rb2_cc"]["p"] == 1
    assert s["gates"]["claude"]["A1_validity"] == "pass" and s["gates"]["claude"]["A3_retest"] == "not run"
    assert s["panel_u0"]["claude+gemini+llama33"]["k"] == 1  # the TIE item: all six pick the same response
    assert s["llama_choice"]["suggestion"] == "keep llama33"
    md = pm.to_markdown(s, ["t"])
    assert "## Gates" in md and "claude" in md
