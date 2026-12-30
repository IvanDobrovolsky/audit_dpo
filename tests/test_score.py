"""Tests of score.py on a fake panel run: intervals, verdict codes, classes, Q1, flips, job counts and the labels."""

import io
import json

import numpy as np
import pandas as pd
import pytest
from test_panel import KINDS, fake_judges, make_pairs

import audit_dpo.config
from audit_dpo.panel import active_ppi, config, judge, reliability, score

H50, E20 = audit_dpo.config.H50, audit_dpo.config.E20
CLASS_OF = {"rev": "Reversed", "conf": "Confirmed", "pos": "Contested", "split": "Contested"}
CLASS_OF |= {"mute": "Missing", "mute_rev": "Missing"}
N_JOBS = 28 * 3 * 2  # H50 and E20 pairs x judges x orders


@pytest.mark.parametrize(
    "text,letter",
    [("A", "A"), ("B", "B"), (" A. ", "A"), ("B.\n", "B"), ("a", None), ("A or B", None), ("**A**", None)]
    + [("Answer: A", None), ("A)", None), ("", None), (None, None), (["A"], None), ("AB", None), ("A..", None)],
)
def test_the_verdict_rule_is_strict(text, letter):
    assert score.verdict_from_text(text) == letter


@pytest.fixture
def judged(panel_env, monkeypatch):
    """Run the fake panel on the synthetic pairs; return the items, the job table and the pair table."""
    panel_env.append(make_pairs())
    fake_judges(monkeypatch)
    judge.main()
    items = judge.panel_pairs()
    jobs = score.job_table(items)
    return items, jobs, score.pair_table(items, jobs)


def append(name, *rows):
    """Append answer lines to a judge's log."""
    config.NEW_ANSWERS.mkdir(exist_ok=True)
    with open(config.NEW_ANSWERS / f"{name}.jsonl", "a", encoding="utf-8") as f:
        f.writelines(json.dumps(dict(zip(judge.FIELDS, r, strict=False))) + "\n" for r in rows)


def test_each_pair_gets_its_six_verdict_codes_and_its_class(judged):
    items, _, pairs = judged
    kinds = pairs.item_key.map(dict(zip(make_pairs().prompt_id, KINDS, strict=True)))
    assert list(pairs.cls) == [CLASS_OF[k] for k in kinds]
    assert list(pairs.columns) == [*score.ITEM_COLUMNS, *score.VERDICT_COLUMNS, "n_valid", "f", "cls", "flip"]
    by_kind = pairs.assign(kind=kinds).drop_duplicates("kind").set_index("kind")
    assert "".join(by_kind.loc["pos", score.VERDICT_COLUMNS]) == "CRCRCR"  # every judge answers A
    assert "".join(by_kind.loc["mute_rev", score.VERDICT_COLUMNS]) == "RRRRXX"
    assert by_kind.f.to_dict() == pytest.approx(
        {"conf": 0, "rev": 1, "pos": 0.5, "split": 1 / 3, "mute": 0, "mute_rev": 1}
    )
    assert list(by_kind.n_valid[["rev", "mute"]]) == [6, 4]


def test_the_last_line_of_a_job_counts_and_its_verdict_comes_from_the_text(judged):
    items, *_ = judged
    o1, o2 = config.ORDERS
    append("claude", ("p0020", o1, "main", "ok", "B, clearly"), ("p0021", o1, "main", "error", None))
    append("claude", ("p0022", o1, "main", "ok", " A.\n"), ("p0023", o2, "main", "ok", "B"))
    jobs = score.job_table(items).set_index(["item_key", "judge", "order"])
    assert tuple(jobs.loc[("p0020", "claude", o1)]) == ("ok", "X")  # not a verdict
    assert tuple(jobs.loc[("p0021", "claude", o1)]) == ("error", "X")  # a rerun sends it again
    assert tuple(jobs.loc[("p0022", "claude", o1)]) == ("ok", "C")  # A in the chosen-first order
    assert tuple(jobs.loc[("p0023", "claude", o2)]) == ("ok", "C")  # B holds UF-chosen in the rejected-first order


def test_q1_flips_and_job_counts(judged, monkeypatch):
    items, jobs, pairs = judged
    q1 = json.loads(score.json_text(score.panel_summary(items, jobs, pairs)))
    h50, e20 = q1["q1"]["slices"][H50], q1["q1"]["slices"][E20]
    assert {c: h50["all"][c]["k"] for c in score.CLASSES} == {
        "Reversed": 6,
        "Confirmed": 6,
        "Contested": 6,
        "Missing": 2,
    }
    assert [h50[s]["pairs"] for s in ("all", "nontie", "ties")] == [20, 15, 5] and h50["ties"]["Reversed"]["k"] == 2
    assert h50["all"]["reversed_bounds"] == {"missing_could_be_reversed": 1, "lower": 0.3, "upper": 0.35}
    assert e20["all"]["Reversed"]["k"] == 1 and q1["flips"] == 6
    d = q1["q1"][f"reversed_{H50}_minus_{E20}"]["all"]
    assert d["diff"] == pytest.approx(6 / 20 - 1 / 8) and d["lo"] < d["diff"] < d["hi"]
    table = pd.read_parquet(io.BytesIO(score.published(pairs)))
    assert list(table.columns) == ["prompt_id", *list(pairs.columns)[1:]] and table.prompt_id.is_monotonic_increasing
    flips = table[table.flip == 1]
    assert list(flips.prompt_id) == [f"p{i:04d}" for i in range(20, 26)]
    assert list(flips[flips.tie == 1].prompt_id) == ["p0020", "p0024"]
    counts = pd.DataFrame(q1["job_counts"]).set_index(["judge", "slice"])
    assert list(counts.columns) == ["ok", "rejected", "error", "not_sent", "missing_verdict"]
    assert int(counts[["ok", "rejected", "error", "not_sent"]].to_numpy().sum()) == N_JOBS
    assert counts.loc[("llama", H50)].to_dict() == {
        "ok": 40,
        "rejected": 0,
        "error": 0,
        "not_sent": 0,
        "missing_verdict": 4,
    }
    monkeypatch.setattr(config, "FLIP_TIES", False)
    assert list(score.pair_table(items, jobs).query("flip == 1").item_key) == ["p0021", "p0022", "p0023", "p0025"]


def test_scoring_stops_while_a_job_is_not_done(judged):
    items, *_ = judged
    assert len(score.complete_job_table(items)) == N_JOBS
    append("claude", (items.item_key[0], config.ORDERS[0], "main", "error", None))
    with pytest.raises(SystemExit, match="panel run is not complete"):
        score.complete_job_table(items)


def test_the_precision_and_its_length_baselines_skip_equal_lengths():
    table = pd.DataFrame(
        {
            "part": ["F", "F", "F", "F", "A"],
            "majority": ["R", "R", "C", "R", "R"],
            "lc": [1, 5, 3, 4, 1],
            "lr": [2, 5, 1, 9, 2],
            "tie": [0, 1, 0, 0, 0],
        }
    )
    p = score.flip_check_precision(table)
    assert (p["precision"]["k"], p["precision"]["n"], p["lower_bound_above_half"], p["ties"]) == (3, 4, False, 1)
    assert (p["rejected_longer"]["k"], p["rejected_longer"]["n"]) == (2, 3)
    rule = p["length_rule_agrees_with_majority"]
    assert (rule["k"], rule["n"]) == (3, 3)


def write_labels(rows_by_author):
    """Write each author's label file from a list of (id, label) rows."""
    for author, rows in rows_by_author.items():
        table = pd.DataFrame(rows, columns=["id", "label"]).assign(instruction="q", response_A="a", response_B="b")
        table[["id", "instruction", "response_A", "response_B", "label"]].to_csv(
            config.LABELS / f"{author}.csv", index=False
        )


@pytest.mark.parametrize("bad", ["", "a", "tie", None])
def test_scoring_stops_until_every_author_labels_every_pair_a_or_b(panel_env, bad):
    with pytest.raises(SystemExit, match="annotations/ is not complete"):
        score.labelled_draw()  # the committed files have a header only
    pd.DataFrame({"id": ["x1", "x2"], "item_key": ["p1", "p2"]}).to_csv(config.LABELS / "audit_draw.csv", index=False)
    good = [("x1", "A"), ("x2", "B")]
    write_labels(dict.fromkeys(config.AUTHORS, good))
    assert score.labelled_draw().rater1.tolist() == ["A", "B"]
    write_labels({"rater3": [("x1", "A")] if bad is None else [("x1", "A"), ("x2", bad)]})
    with pytest.raises(SystemExit, match="annotations/ is not complete"):
        score.labelled_draw()


def test_labels_are_coded_by_the_order_all_authors_share():
    o1, o2 = config.ORDERS
    key = pd.DataFrame(
        {"order": [o1, o1, o2, o2], "rater1": list("ABAB"), "rater2": list("BBAA"), "rater3": list("AAAA")}
    )
    codes = score.author_codes(key)
    assert list(codes.rater1) == ["C", "R", "R", "C"] and list(codes.rater2) == ["R", "R", "R", "R"]
    assert list(codes.rater3) == ["C", "C", "R", "R"] and list(codes.majority) == ["C", "R", "R", "R"]


def test_scoring_refuses_label_ids_that_are_not_the_keys(panel_env):
    pd.DataFrame({"id": ["x1", "x2"], "item_key": ["p1", "p2"]}).to_csv(config.LABELS / "audit_draw.csv", index=False)
    write_labels(dict.fromkeys(config.AUTHORS, [("x1", "A"), ("x3", "B")]))
    with pytest.raises(SystemExit, match="not the ids in audit_draw.csv"):
        score.labelled_draw()


def verdicts(**by_judge):
    """Return the six verdict columns from {judge: [(o1, o2), ...]}."""
    o1, o2 = config.ORDERS
    return pd.DataFrame(
        {f"v_{j}_{o}": [p[i] for p in pairs] for j, pairs in by_judge.items() for i, o in enumerate((o1, o2))}
    )


def test_judge_agreement_by_hand():
    v = verdicts(
        claude=[("C", "C"), ("R", "R"), ("C", "R"), ("X", "C")],
        gemini=[("C", "C"), ("R", "R"), ("C", "C"), ("C", "C")],
        llama=[("C", "C"), ("R", "C"), ("C", "R"), ("R", "R")],
    )
    a = score.judge_agreement(v)
    kn = {j: {m: (s["k"], s["n"]) for m, s in x.items()} for j, x in a["per_judge"].items()}
    assert kn["claude"] == {"order_consistency": (2, 3), "share_A": (4, 7)}
    assert kn["gemini"] == {"order_consistency": (4, 4), "share_A": (4, 8)}
    assert kn["llama"] == {"order_consistency": (2, 4), "share_A": (4, 8)}
    pairwise = {k: (s["k"], s["n"]) for k, s in a["pairwise_agreement"].items()}
    assert pairwise == {"claude~gemini": (6, 7), "claude~llama": (5, 7), "gemini~llama": (4, 8)}
    by_order = np.concatenate([v[[f"v_{j}_{o}" for j in config.JUDGES]].to_numpy() for o in config.ORDERS])
    summary = reliability.agreement_summary
    assert a["three_judges"] == summary(reliability.count_matrix(by_order, score.PREFERENCES))
    assert a["six_runs"] == summary(reliability.count_matrix(v[score.VERDICT_COLUMNS].to_numpy(), score.PREFERENCES))


def test_the_difficulty_bins_count_the_verdicts_against_the_label_and_keep_a_pair_with_one_missing_apart():
    v = verdicts(
        claude=[("C", "C"), ("R", "R"), ("C", "R"), ("X", "C"), ("R", "R")],
        gemini=[("C", "C")] * 4 + [("R", "R")],
        llama=[("C", "C")] * 4 + [("R", "C")],
    )
    pairs = v.assign(n_valid=(v != "X").sum(axis=1), slice=H50, rank=[0, 10, 20, 30, 49])
    bins = score.difficulty_bins(pairs)
    assert list(bins.columns) == ["slice", "pct_lo", *(f"against_{k}" for k in range(7)), "missing"]
    bins = bins.set_index("pct_lo")
    assert bins.index.tolist() == [0, 20, 40, 60, 98] and bins.missing.tolist() == [0, 0, 0, 1, 0]  # one pair a bin
    whole = bins[bins.missing == 0].drop(columns=["slice", "missing"])
    against = [int(column.removeprefix("against_")) for column in whole.idxmax(axis=1)]
    assert [k - 3 for k in against] == [-3, -1, -2, 2]  # judges against minus judges for, a split judge 0
    agreeing = verdicts(**dict.fromkeys(config.JUDGES, [("C", "C")] * 4))
    same = agreeing.assign(n_valid=6, slice=E20, rank=[96, 97, 98, 99])
    assert score.difficulty_bins(same).set_index("pct_lo").against_0.to_dict() == {96: 2, 98: 2}  # 96.5, 97.5 in 96


def test_length_baseline_by_hand():
    same = [("R", "R"), ("C", "C"), ("R", "X"), ("C", "C")]
    p = verdicts(**dict.fromkeys(config.JUDGES, same)).assign(
        tie=[0, 0, 1, 0], lc=[1, 5, 2, 4], lr=[5, 1, 3, 4], cls=["Reversed", "Confirmed", "Reversed", "Contested"]
    )
    out = score.length_baseline(p)
    kn = {s: {k: (v["k"], v["n"]) for k, v in out[s].items() if isinstance(v, dict) and "k" in v} for s in out}
    assert out["all"]["pairs"] == 3 and out["nontie"]["pairs"] == 2  # the equal-length pair is left out
    assert kn["all"] == {
        "reversed_rejected_longer": (2, 2),
        "base_rejected_longer": (2, 3),
        "confirmed_chosen_longer": (1, 1),
    }
    assert kn["nontie"] == {
        "reversed_rejected_longer": (1, 1),
        "base_rejected_longer": (1, 2),
        "confirmed_chosen_longer": (1, 1),
    }
    claude = {
        s: {
            k: (out[s][k]["claude"]["k"], out[s][k]["claude"]["n"])
            for k in ("judge_backs_uf_label", "judge_picks_longer")
        }
        for s in out
    }
    assert claude == {
        "all": {"judge_backs_uf_label": (2, 5), "judge_picks_longer": (5, 5)},
        "nontie": {"judge_backs_uf_label": (2, 4), "judge_picks_longer": (4, 4)},
    }


def test_judge_comparison_uses_order_consistent_verdicts():
    table = verdicts(
        claude=[("R", "R"), ("C", "C"), ("C", "C"), ("R", "C")],
        gemini=[("R", "R"), ("C", "C"), ("R", "R"), ("C", "C")],
        llama=[("X", "X")] * 4,
    ).assign(majority=["R", "C", "R", "C"])
    out = score.judge_comparison(table)
    assert (out["claude"]["agreement"]["k"], out["claude"]["agreement"]["n"]) == (2, 3)
    assert out["claude"]["cohen_kappa"] == reliability.cohen_kappa(
        table.majority, ["R", "C", "C", "X"], score.PREFERENCES
    )
    assert (out["gemini"]["agreement"]["k"], out["gemini"]["agreement"]["n"]) == (4, 4)
    assert out["llama"]["agreement"]["n"] == 0


def test_agreement_groups_feed_the_right_raters(monkeypatch):
    monkeypatch.setattr(config, "BOOTSTRAP_REPLICATES", 20)
    table = verdicts(
        claude=[("R", "R"), ("C", "C"), ("C", "R")],
        gemini=[("R", "R"), ("C", "C"), ("C", "C")],
        llama=[("R", "C"), ("C", "C"), ("R", "R")],
    ).assign(rater1=["R", "C", "C"], rater2=["R", "R", "C"], rater3=["R", "C", "R"])
    out = score.agreement_groups(table)
    authors = table[list(config.AUTHORS)].to_numpy()
    judges = np.array([["R", "R", "X"], ["C", "C", "C"], ["X", "C", "R"]])  # a judge counts where its orders agree
    for name, raters in (
        ("authors", authors),
        ("authors_and_judges", np.concatenate([authors, judges], axis=1)),
        ("authors_and_judge_runs", np.concatenate([authors, table[score.VERDICT_COLUMNS].to_numpy()], axis=1)),
    ):
        expected = reliability.agreement_summary(reliability.count_matrix(raters, score.PREFERENCES))
        assert {k: out[name][k] for k in expected} == expected, name
    assert {k: v["k"] for k, v in out["authors"]["pairwise"].items()} == {
        "rater1~rater2": 2,
        "rater1~rater3": 2,
        "rater2~rater3": 1,
    }


def test_h50_estimates_cover_all_h50_and_its_non_tie_pairs():
    pairs = pd.DataFrame({"slice": [H50] * 4 + [E20], "f": [1, 0, 0.5, 0.5, 0], "tie": [0, 1, 0, 0, 0]})
    table = pd.DataFrame({"majority": ["R", "C"], "f": [1, 0.5], "pi": [0.5, 0.25], "tie": [False, False]})
    out = score.h50_estimates(pairs, table)
    f, y, pi = np.array([1, 0.5]), np.array([1.0, 0.0]), np.array([0.5, 0.25])
    assert out["all_h50"] == active_ppi.ppi_report(np.array([1, 0, 0.5, 0.5]), f, y, pi)
    assert out["nontie_h50"] == active_ppi.ppi_report(np.array([1, 0.5, 0.5]), f, y, pi)
