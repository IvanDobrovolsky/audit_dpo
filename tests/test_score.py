"""Tests of score.py on a fake panel run: intervals, verdict codes, classes, Q1, flips, job counts and the labels."""

import io
import json

import pandas as pd
import pytest
from test_panel import KINDS, fake_judges, make_pairs

import audit_dpo.config
from experiment_01_judge_panel import config, panel, score

H50, E20 = audit_dpo.config.H50, audit_dpo.config.E20
CLASS_OF = {"rev": "Reversed", "conf": "Confirmed", "pos": "Contested", "split": "Contested"}
CLASS_OF |= {"mute": "Missing", "mute_rev": "Missing"}
N_JOBS = 28 * 3 * 2  # H50 and E20 pairs x judges x orders


def test_wilson_and_newcombe_intervals_match_newcombe_1998():
    # Newcombe (1998), Stat Med 17:857-872, Table I: 81/263 -> 0.2553 to 0.3662; 15/148 -> 0.0624 to 0.1605
    assert score.wilson_interval(81, 263) == pytest.approx((0.2553, 0.3662), abs=5e-5)
    assert score.wilson_interval(15, 148) == pytest.approx((0.0624, 0.1605), abs=5e-5)
    assert score.wilson_interval(0, 10)[0] == 0.0 and score.wilson_interval(10, 10)[1] == 1.0
    assert score.wilson_proportion(0, 0) == {"k": 0, "n": 0, "p": None, "lo": None, "hi": None}
    # Newcombe (1998), Stat Med 17:873-890, example (a): 56/70 - 48/80, method 10 -> 0.0524 to 0.3339
    d = score.newcombe_difference(56, 70, 48, 80)
    assert d["diff"] == pytest.approx(0.2) and (d["lo"], d["hi"]) == pytest.approx((0.0524, 0.3339), abs=5e-5)
    assert score.newcombe_difference(1, 0, 1, 2)["diff"] is None


def test_share_counts_hits_only_among_the_selected_entries():
    s = score.share([True, True, False, True], [True, False, True, True])
    assert (s["k"], s["n"]) == (2, 3) and s == score.wilson_proportion(2, 3)


@pytest.fixture
def judged(exp1, monkeypatch):
    """Run the fake panel on the synthetic pairs; return the items, the job table and the pair table."""
    exp1.append(make_pairs())
    fake_judges(monkeypatch)
    panel.main()
    items = panel.panel_pairs()
    jobs = score.job_table(items)
    return items, jobs, score.pair_table(items, jobs)


def append(judge, *rows):
    """Append answer lines to a judge's log."""
    config.NEW_ANSWERS.mkdir(exist_ok=True)
    with open(config.NEW_ANSWERS / f"{judge}.jsonl", "a", encoding="utf-8") as f:
        f.writelines(json.dumps(dict(zip(panel.FIELDS, r, strict=False))) + "\n" for r in rows)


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
    append("claude", ("p0022", o1, "main", "ok", " A.\n"), ("p0023", o2, "plain", "ok", "B"))
    jobs = score.job_table(items).set_index(["item_key", "judge", "order"])
    assert tuple(jobs.loc[("p0020", "claude", o1)]) == ("ok", "X")  # not a verdict
    assert tuple(jobs.loc[("p0021", "claude", o1)]) == ("error", "X")  # a rerun sends it again
    assert tuple(jobs.loc[("p0022", "claude", o1)]) == ("ok", "C")  # A in the chosen-first order
    assert tuple(jobs.loc[("p0023", "claude", o2)]) == ("ok", "R")  # another prompt's line is kept apart
    plain = score.job_table(items, "plain").set_index(["item_key", "judge", "order"])
    assert tuple(plain.loc[("p0023", "claude", o2)]) == ("ok", "C")  # B holds UF-chosen in the rejected-first order
    assert (plain.status == "not_sent").sum() == len(plain) - 1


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
    with pytest.raises(SystemExit, match=r"not complete \(prompt plain\)"):
        score.complete_job_table(items, "plain")  # never sent
    append("claude", (items.item_key[0], config.ORDERS[0], "main", "error", None))
    with pytest.raises(SystemExit, match=r"panel run is not complete \(prompt main\)"):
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
def test_scoring_stops_until_every_author_labels_every_pair_a_or_b(exp1, bad):
    with pytest.raises(SystemExit, match="labels/ is not complete"):
        score.labelled_key()  # the committed files have a header only
    pd.DataFrame({"id": ["x1", "x2"], "item_key": ["p1", "p2"]}).to_csv(config.LABELS / "key.csv", index=False)
    good = [("x1", "A"), ("x2", "B")]
    write_labels(dict.fromkeys(config.AUTHORS, good))
    assert score.labelled_key().rater1.tolist() == ["A", "B"]
    write_labels({"rater3": [("x1", "A")] if bad is None else [("x1", "A"), ("x2", bad)]})
    with pytest.raises(SystemExit, match="labels/ is not complete"):
        score.labelled_key()


def test_labels_are_coded_by_the_order_all_authors_share():
    o1, o2 = config.ORDERS
    key = pd.DataFrame(
        {"order": [o1, o1, o2, o2], "rater1": list("ABAB"), "rater2": list("BBAA"), "rater3": list("AAAA")}
    )
    codes = score.author_codes(key)
    assert list(codes.rater1) == ["C", "R", "R", "C"] and list(codes.rater2) == ["R", "R", "R", "R"]
    assert list(codes.rater3) == ["C", "C", "R", "R"] and list(codes.majority) == ["C", "R", "R", "R"]


def test_scoring_refuses_label_ids_that_are_not_the_keys(exp1):
    pd.DataFrame({"id": ["x1", "x2"], "item_key": ["p1", "p2"]}).to_csv(config.LABELS / "key.csv", index=False)
    write_labels(dict.fromkeys(config.AUTHORS, [("x1", "A"), ("x3", "B")]))
    with pytest.raises(SystemExit, match="not the ids in key.csv"):
        score.labelled_key()
