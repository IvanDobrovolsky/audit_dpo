"""Tests of the census scorer on synthetic runs: classes, Q1, flips, completeness, the label gate and reruns."""

import json

import pandas as pd
import pytest
from test_audit_labels import write_label_files, write_labelled_audit

import census_verdicts as V
import config
import score_census as S
from audit_dpo.hashspec import file_sha256

# The six verdict codes of each kind, in VERDICT_COLUMNS order (judge by judge, o1 then o2).
KINDS = {
    "rev": "RRRRRR",
    "conf": "CCCCCC",
    "slot": "CRCRCR",  # every judge answers A in both orders
    "split": "RRRRCC",  # the last judge disagrees
    "miss_r": "RRRRRX",  # could still be Reversed
    "miss_c": "CCCCCX",
}
# part, tie, kind, lc, lr, source, task, fg_chosen, fg_rejected, UF score gap
PAIRS = [
    ("H50", 0, "rev", 10, 20, "flan", 1, 3.0, 4.0, 1.0),
    ("H50", 0, "rev", 10, 20, "sharegpt", 0, 4.0, 3.0, 2.5),
    ("H50", 1, "rev", 10, 20, "flan", 1, 3.0, 3.0, 0.0),
    ("H50", 0, "conf", 30, 20, "sharegpt", 0, 4.0, 3.0, 5.0),
    ("H50", 0, "slot", 10, 10, "flan", 1, None, 3.0, 0.5),
    ("H50", 0, "split", 10, 20, "evol_instruct", 0, 4.0, 3.0, 1.5),
    ("H50", 0, "miss_r", 10, 20, "flan", 1, 3.0, 4.0, 3.0),
    ("H50", 0, "miss_c", 10, 20, "flan", 1, 3.0, 4.0, 3.0),
    ("E20", 0, "rev", 10, 20, "flan", 1, 3.0, 4.0, 1.0),
    ("E20", 0, "conf", 30, 20, "sharegpt", 0, 4.0, 3.0, 2.0),
    ("E20", 0, "conf", 30, 20, "sharegpt", 0, 4.0, 3.0, 4.0),
    ("E20", 1, "conf", 30, 20, "flan", 1, 3.0, 3.0, 0.0),
]
FIRST = "p00|claude|o1"


def letter(code, order):
    """Return the slot letter of a verdict code: o1 puts the UF-chosen answer in slot A."""
    return "A" if (code == "C") == (order == "o1") else "B"


def record(key, attempt, code, text, final=True):
    verdict = text.strip().rstrip(".") if code == "VALID" else None
    return {"request_key": key, "attempt": attempt, "code": code, "verdict": verdict, "text": text, "final": final}


def make_run(root, open_codes=None):
    """Write a synthetic census run under ``root/runs`` and return its folder and UF score gaps.

    ``open_codes`` maps a request key to "NOT_SENT" (no record) or the final code it ends on.
    """
    open_codes = open_codes or {}
    run = root / "runs" / config.CENSUS_RUN
    run.mkdir(parents=True)
    items, requests, raw = [], [], []
    for i, (part, tie, kind, lc, lr, source, task, fc, fr, _) in enumerate(PAIRS):
        pid = f"p{i:02d}"
        items.append(dict(item_key=f"uf:{pid}", prompt_id=pid, part=part, rank=i, tie=tie, lc=lc, lr=lr))
        items[-1] |= dict(source=source, task=task, fg_chosen=fc, fg_rejected=fr)
        for col, code in zip(V.VERDICT_COLUMNS, KINDS[kind], strict=True):
            _, judge, order = col.split("_")
            key = f"{pid}|{judge}|{order}"
            requests.append(dict(request_key=key, item_key=f"uf:{pid}", judge=judge, order=order, prompt="main"))
            if open_codes.get(key) == "NOT_SENT":
                continue
            if key in open_codes:
                raw.append(record(key, 1, open_codes[key], ""))
            elif code == "X":
                raw.append(record(key, 1, "INVALID", "Response A"))
            else:
                raw.append(record(key, 1, "VALID", letter(code, order) + ("." if i % 2 else "")))
    if FIRST not in open_codes:  # a retry, then a HALT that a resume sent again: the last final record counts
        raw[:1] = [
            record(FIRST, 1, "API_ERROR", "", final=False),
            record(FIRST, 2, "HALT", ""),
            {**raw[0], "attempt": 3},
        ]
    pd.DataFrame(items).to_csv(run / "items.csv", index=False)
    (run / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in requests))
    (run / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
    manifest = {"run_id": config.CENSUS_RUN, "kind": "census", "requests_sha256": file_sha256(run / "requests.jsonl")}
    (run / "manifest.json").write_text(json.dumps(manifest))
    return run, pd.Series({f"p{i:02d}": p[-1] for i, p in enumerate(PAIRS)})


def read_json(path):
    return json.loads(path.read_text())


def test_pairs_get_their_verdict_codes_and_classes(tmp_path):
    run, _ = make_run(tmp_path)
    pairs = V.load_pairs(run)
    cls = ["Reversed"] * 3 + ["Confirmed", "Contested", "Contested", "Missing", "Missing"]
    assert list(pairs.cls) == [*cls, "Reversed", "Confirmed", "Confirmed", "Confirmed"]
    assert "".join(pairs.loc[4, V.VERDICT_COLUMNS]) == "CRCRCR" and "".join(pairs.loc[6, V.VERDICT_COLUMNS]) == "RRRRRX"
    assert list(pairs.n_valid[[0, 6]]) == [6, 5]
    assert list(pairs.f[[0, 3, 4, 5, 6]]) == pytest.approx([1.0, 0.0, 0.5, 4 / 6, 1.0])
    req = V.load_requests(run).set_index("request_key")
    assert req.loc["p04|claude|o2", "v"] == "R"  # slot A holds the UF-rejected answer in o2
    assert req.loc[FIRST, "code"] == "VALID"


def test_verdicts_come_from_the_raw_text_by_the_one_rule(tmp_path):
    run, _ = make_run(tmp_path)
    recoded = [
        {**record("p01|claude|o1", 2, "VALID", "B"), "text": "B, clearly"},  # recorded VALID, but the text is not
        {**record("p03|claude|o1", 2, "INVALID", ""), "text": " B.\n"},  # recorded INVALID, but the text is B
        record("p03|claude|o2", 2, "REJECTED", ""),
    ]
    with open(run / "raw.jsonl", "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in recoded)
    req = V.load_requests(run).set_index("request_key")
    assert tuple(req.loc["p01|claude|o1", ["code", "v"]]) == ("INVALID", "X")
    assert tuple(req.loc["p03|claude|o1", ["code", "v"]]) == ("VALID", "R")
    assert tuple(req.loc["p03|claude|o2", ["code", "v"]]) == ("REJECTED", "X")
    assert V.read_final_records(run)["p03|claude|o1"] == ("VALID", "B")
    assert V.open_request_count(run) == 0


def test_raw_records_and_requests_must_match(tmp_path):
    run, gaps = make_run(tmp_path)
    with open(run / "raw.jsonl", "a") as f:
        f.write(json.dumps(record("p99|claude|o1", 1, "VALID", "A")) + "\n")
    with pytest.raises(V.NotReadyError, match="not in requests"):
        V.load_pairs(run)
    run2, _ = make_run(tmp_path / "b")
    lines = (run2 / "requests.jsonl").read_text().splitlines()
    (run2 / "requests.jsonl").write_text("\n".join(lines[1:]) + "\n")
    (run2 / "raw.jsonl").write_text("")
    with pytest.raises(V.NotReadyError, match="cover every item"):
        V.load_pairs(run2)
    with pytest.raises(V.NotReadyError, match="pinned UF-binarized"):
        S.score_run(make_run(tmp_path / "c")[0], gaps.replace(0.0, 1.0), tmp_path / "results")


def test_q1_counts_shares_bounds_and_difference(tmp_path):
    run, gaps = make_run(tmp_path)
    assert S.score_run(run, gaps, tmp_path / "results")
    q1 = read_json(tmp_path / "results" / "q1.json")
    assert q1["census"]["complete"] and q1["census"]["open_requests"] == {} and q1["census"]["requests"] == 72
    h50, e20 = q1["q1"]["parts"]["H50"], q1["q1"]["parts"]["E20"]
    assert {c: h50["all"][c]["k"] for c in V.CLASSES} == {"Reversed": 3, "Confirmed": 1, "Contested": 2, "Missing": 2}
    assert [h50[s]["pairs"] for s in ("all", "nontie", "ties")] == [8, 7, 1]
    assert h50["nontie"]["Reversed"]["k"] == 2 and h50["ties"]["Reversed"]["k"] == 1
    assert h50["all"]["Contested or Missing"]["k"] == 4
    assert h50["all"]["reversed_bounds"] == {"missing_could_be_reversed": 1, "lower": 0.375, "upper": 0.5}
    assert e20["all"]["Reversed"]["k"] == 1 and e20["ties"]["Confirmed"]["k"] == 1
    d = q1["q1"]["reversed_H50_minus_E20"]
    assert d["all"]["diff"] == pytest.approx(3 / 8 - 1 / 4) and d["all"]["lo"] < d["all"]["diff"] < d["all"]["hi"]
    assert d["all"]["bounds_for_missing"] == pytest.approx({"lower": 3 / 8 - 1 / 4, "upper": 4 / 8 - 1 / 4})
    assert d["nontie"]["diff"] == pytest.approx(2 / 7 - 1 / 3, abs=1e-6)


@pytest.mark.parametrize("flip_ties,want", [(True, ["p00", "p01", "p02"]), (False, ["p00", "p01"])])
def test_flip_list_follows_the_tie_setting(tmp_path, monkeypatch, flip_ties, want):
    monkeypatch.setattr(config, "FLIP_TIES", flip_ties)
    run, gaps = make_run(tmp_path)
    assert S.score_run(run, gaps, tmp_path / "results")
    flips = pd.read_csv(tmp_path / "results" / "flips.csv", dtype={"prompt_id": str})
    assert list(flips.prompt_id) == want and list(flips.columns) == ["prompt_id", "tie"]  # never the E20 reversal
    ties = pd.read_csv(tmp_path / "results" / "reversed_ties.csv", dtype={"prompt_id": str})
    assert list(ties.prompt_id) == ["p02"] and list(ties.flip) == [int(flip_ties)]
    assert read_json(tmp_path / "results" / "q1.json")["flips"] == len(want)
    assert not (tmp_path / "results" / "flips_INCOMPLETE.csv").exists()


@pytest.mark.parametrize("code", ["NOT_SENT", "API_ERROR", "HALT"])
def test_an_open_request_leaves_the_census_incomplete(tmp_path, code):
    run, gaps = make_run(tmp_path, {"p01|gemini|o2": code})
    results = tmp_path / "results"
    results.mkdir()
    (results / "flips.csv").write_text("stale\n")
    assert not S.score_run(run, gaps, results)
    assert not (results / "flips.csv").exists() and (results / "flips_INCOMPLETE.csv").exists()
    census = read_json(results / "q1.json")["census"]
    assert census["open_requests"] == {code: 1} and not census["complete"]
    assert V.open_request_count(run) == 1
    pairs = pd.read_csv(run / "pairs.csv", dtype={"prompt_id": str})
    assert pairs.cls[1] == "Missing" and pairs.v_gemini_o2[1] == "X"
    codes = pd.read_csv(results / "final_codes.csv").set_index(["judge", "part"])
    assert codes.loc[("gemini", "H50"), code] == 1


def test_a_rejected_request_is_final_and_counts_as_a_missing_verdict(tmp_path):
    run, gaps = make_run(tmp_path, {"p01|gemini|o2": "REJECTED"})
    assert S.score_run(run, gaps, tmp_path / "results") and V.open_request_count(run) == 0
    assert read_json(tmp_path / "results" / "q1.json")["census"]["open_requests"] == {}
    pairs = pd.read_csv(run / "pairs.csv", dtype={"prompt_id": str})
    assert pairs.cls[1] == "Missing" and pairs.v_gemini_o2[1] == "X"
    codes = pd.read_csv(tmp_path / "results" / "final_codes.csv").set_index(["judge", "part"])
    assert codes.loc[("gemini", "H50"), "REJECTED"] == 1 and (tmp_path / "results" / "flips.csv").exists()


def test_judge_agreement_and_length_baseline(tmp_path):
    run, gaps = make_run(tmp_path)
    S.score_run(run, gaps, tmp_path / "results")
    ag = read_json(tmp_path / "results" / "agreement.json")
    claude, llama = ag["all"]["per_judge"]["claude"], ag["all"]["per_judge"]["llama33"]
    assert (claude["order_consistency"]["k"], claude["order_consistency"]["n"]) == (11, 12)  # the slot pair
    assert (llama["order_consistency"]["k"], llama["order_consistency"]["n"]) == (9, 10)  # two pairs lack o2
    assert claude["share_A"]["k"] == 13  # one A per Reversed or Confirmed pair, two for the slot pair
    six = ag["all"]["six_runs"]
    assert six["fleiss_kappa"]["n_units"] == 10 and six["krippendorff_alpha"]["n_units"] == 12
    assert ag["all"]["pairwise_agreement"]["claude~gemini"]["p"] == 1.0
    assert ag["H50"]["three_judges"]["n_units"] == 16
    lb = read_json(tmp_path / "results" / "length_baseline.json")["H50"]
    assert lb["all"]["pairs"] == 7 and lb["nontie"]["pairs"] == 6  # the slot pair has equal lengths
    assert (lb["all"]["reversed_rejected_longer"]["k"], lb["all"]["reversed_rejected_longer"]["n"]) == (3, 3)
    assert (lb["all"]["base_rejected_longer"]["k"], lb["all"]["base_rejected_longer"]["n"]) == (6, 7)
    assert lb["all"]["confirmed_chosen_longer"]["p"] == 1.0
    picks = lb["all"]["judge_picks_longer"]["claude"]
    assert (picks["k"], picks["n"]) == (12, 14)  # both orders of every pair but p07, which backs the shorter answer


def test_splits_and_final_codes(tmp_path):
    run, gaps = make_run(tmp_path)
    S.score_run(run, gaps, tmp_path / "results")
    t = pd.read_csv(tmp_path / "results" / "splits.csv").set_index(["split", "part", "level"]).sort_index()
    assert set(t.index.get_level_values("split")) == {"gap", "longer", "source", "task", "aspects"}
    for split in ("gap", "longer", "source", "task", "aspects"):
        assert t.loc[(split, "H50")].pairs.sum() == 8
    gap = t.loc[("gap", "H50")]
    assert dict(gap.pairs) == {"(0, 1]": 2, "(1, 2]": 1, "(2, 4]": 3, "0 (tie)": 1, "above 4": 1}
    assert gap.loc["above 4", "Confirmed"] == 1 and gap.loc["(2, 4]", "Missing"] == 2
    aspects = t.loc[("aspects", "H50")]
    assert dict(aspects.pairs) == {"agree with the label": 3, "equal": 1, "missing": 1, "reverse the label": 3}
    assert t.loc[("longer", "H50", "same length"), "Contested"] == 1
    assert t.loc[("task", "E20", "task"), "reversed_share"] == pytest.approx(0.5)
    codes = pd.read_csv(tmp_path / "results" / "final_codes.csv").set_index(["judge", "part"])
    assert list(codes.columns) == list(V.FINAL_CODES)
    assert codes.loc[("llama33", "H50"), "INVALID"] == 2 and codes.loc[("claude", "H50"), "VALID"] == 16


def test_a_rerun_writes_identical_files(tmp_path):
    run, gaps = make_run(tmp_path)
    results = tmp_path / "results"
    S.score_run(run, gaps, results)
    first = {p.name: p.read_bytes() for p in [*results.iterdir(), run / "pairs.csv"]}
    S.score_run(run, gaps, results)
    assert {p.name: p.read_bytes() for p in [*results.iterdir(), run / "pairs.csv"]} == first
    assert set(first) == {
        *("q1.json", "flips.csv", "reversed_ties.csv", "agreement.json", "length_baseline.json"),
        *("final_codes.csv", "splits.csv", "pairs.csv"),
    }


def test_main_says_so_and_exits_0_when_there_is_no_census_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    S.main()
    assert capsys.readouterr().out == "score_census: no census run yet\n" and not (tmp_path / "results").exists()


def test_main_refuses_until_the_audit_drawn_from_this_census_is_labelled(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    _, gaps = make_run(tmp_path)
    monkeypatch.setattr(S, "uf_score_gaps", lambda: gaps)
    census = tmp_path / "runs" / config.CENSUS_RUN
    requests = census / "requests.jsonl"
    requests.write_text(requests.read_text() + "\n")
    with pytest.raises(SystemExit, match="matches its manifest"):
        S.main()
    requests.write_text(requests.read_text()[:-1])
    with pytest.raises(SystemExit, match="not back yet"):
        S.main()
    audit = tmp_path / "runs" / config.AUDIT_RUN
    write_labelled_audit(audit, census)
    write_label_files(audit, {"wen": "id,label\nx1,A\nx2,A\nx3, \n"})
    with pytest.raises(SystemExit, match="exactly A or B"):
        S.main()
    write_label_files(audit, {})
    raw = census / "raw.jsonl"
    raw.write_text(raw.read_text() + "\n")
    with pytest.raises(SystemExit, match="changed since the audit was drawn"):
        S.main()
    assert not (tmp_path / "results").exists() and not (census / "pairs.csv").exists()
    raw.write_text(raw.read_text()[:-1])
    S.main()
    assert "is complete" in capsys.readouterr().out and (tmp_path / "results" / "flips.csv").exists()


def test_main_exits_with_an_error_on_an_incomplete_census(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    _, gaps = make_run(tmp_path, {"p03|claude|o1": "NOT_SENT"})
    monkeypatch.setattr(S, "uf_score_gaps", lambda: gaps)
    census = tmp_path / "runs" / config.CENSUS_RUN
    write_labelled_audit(tmp_path / "runs" / config.AUDIT_RUN, census)  # draw_audit itself refuses this census
    with pytest.raises(SystemExit, match="open requests"):
        S.main()
    assert (tmp_path / "results" / "flips_INCOMPLETE.csv").exists()
