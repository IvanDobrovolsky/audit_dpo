"""Tests of score.py on synthetic runs and labels: intervals, Q1, flips, agreement, the audit, the gate and reproduce."""

import json

import numpy as np
import pandas as pd
import pytest
from test_audit import H50_PLAN, fill, kind_of, make_panel
from test_panel import write_panel

import audit_dpo.config
from audit_dpo import results, ultrafeedback
from experiment_01_judge_panel import audit, config, panel, reproduce, score

PANEL_FILES = {"q1.json", "flips.csv", "reversed_ties.csv", "agreement.json", "length_baseline.json", "final_codes.csv"}


def read_json(path):
    return json.loads(path.read_text())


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
    assert score.share(np.array([], dtype=bool), np.array([], dtype=bool))["p"] is None


def write_scores(folder, items, results_dir):
    """Score the run in ``folder`` and write its results and pair table, as main does."""
    pairs, files = score.panel_results(folder, items, results_dir)
    results.write({folder / "pairs.csv": results.as_text(pairs), **files})


@pytest.fixture
def run_dir(tmp_path):
    """Write a synthetic panel run; return its folder, its items and the results folder."""
    return tmp_path / "panel", write_panel(tmp_path / "panel"), tmp_path / "results"


def test_q1_counts_shares_bounds_and_difference(run_dir):
    folder, items, results_dir = run_dir
    write_scores(folder, items, results_dir)
    q1 = read_json(results_dir / "q1.json")
    assert q1["jobs"] == 72 and q1["flips"] == 3
    h50, e20 = q1["q1"]["parts"]["H50"], q1["q1"]["parts"]["E20"]
    counts = {c: h50["all"][c]["k"] for c in panel.CLASSES}
    assert counts == {"Reversed": 3, "Confirmed": 1, "Contested": 2, "Missing": 2}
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
def test_flip_list_follows_the_tie_setting(run_dir, monkeypatch, flip_ties, want):
    folder, items, results_dir = run_dir
    monkeypatch.setattr(config, "FLIP_TIES", flip_ties)
    write_scores(folder, items, results_dir)
    flips = pd.read_csv(results_dir / "flips.csv", dtype={"prompt_id": str})
    assert list(flips.prompt_id) == want and list(flips.columns) == ["prompt_id", "tie"]  # never the E20 reversal
    ties = pd.read_csv(results_dir / "reversed_ties.csv", dtype={"prompt_id": str})
    assert list(ties.prompt_id) == ["p02"] and list(ties.flip) == [int(flip_ties)]
    assert read_json(results_dir / "q1.json")["flips"] == len(want)


@pytest.mark.parametrize("code", ["NOT_SENT", "API_ERROR", "HALT"])
def test_an_open_job_is_refused_and_nothing_is_written(tmp_path, code):
    items = write_panel(tmp_path / "panel", open_codes={("gemini", "uf:p01", config.REJECTED_FIRST): code})
    with pytest.raises(ValueError, match="1 open jobs"):
        write_scores(tmp_path / "panel", items, tmp_path / "results")
    assert not (tmp_path / "results").exists() and not (tmp_path / "panel" / "pairs.csv").exists()


def test_a_rejected_job_is_final_and_leaves_a_missing_verdict(tmp_path):
    items = write_panel(tmp_path / "panel", open_codes={("gemini", "uf:p01", config.REJECTED_FIRST): "REJECTED"})
    write_scores(tmp_path / "panel", items, tmp_path / "results")
    pairs = pd.read_csv(tmp_path / "panel" / "pairs.csv", dtype={"prompt_id": str})
    assert pairs.cls[1] == "Missing" and pairs.v_gemini_o2[1] == "X"
    codes = pd.read_csv(tmp_path / "results" / "final_codes.csv").set_index(["judge", "part"])
    assert codes.loc[("gemini", "H50"), "REJECTED"] == 1


def test_judge_agreement_length_baseline_and_final_codes(run_dir):
    folder, items, results_dir = run_dir
    write_scores(folder, items, results_dir)
    ag = read_json(results_dir / "agreement.json")
    claude, llama = ag["all"]["per_judge"]["claude"], ag["all"]["per_judge"]["llama"]
    assert (claude["order_consistency"]["k"], claude["order_consistency"]["n"]) == (11, 12)  # the slot pair
    assert (llama["order_consistency"]["k"], llama["order_consistency"]["n"]) == (9, 10)  # two pairs lack o2
    assert claude["share_A"]["k"] == 13  # one A per Reversed or Confirmed pair, two for the slot pair
    six = ag["all"]["six_runs"]
    assert six["fleiss_kappa"]["n_units"] == 10 and six["krippendorff_alpha"]["n_units"] == 12
    assert ag["all"]["pairwise_agreement"]["claude~gemini"]["p"] == 1.0
    assert ag["H50"]["three_judges"]["n_units"] == 16
    lb = read_json(results_dir / "length_baseline.json")["H50"]
    assert lb["all"]["pairs"] == 7 and lb["nontie"]["pairs"] == 6  # the slot pair has equal lengths
    assert (lb["all"]["reversed_rejected_longer"]["k"], lb["all"]["reversed_rejected_longer"]["n"]) == (3, 3)
    assert (lb["all"]["base_rejected_longer"]["k"], lb["all"]["base_rejected_longer"]["n"]) == (6, 7)
    assert lb["all"]["confirmed_chosen_longer"]["p"] == 1.0
    picks = lb["all"]["judge_picks_longer"]["claude"]
    assert (picks["k"], picks["n"]) == (12, 14)  # both orders of every pair but p07, which backs the shorter answer
    codes = pd.read_csv(results_dir / "final_codes.csv").set_index(["judge", "part"])
    assert list(codes.columns) == list(panel.LAST_CODES)
    assert codes.loc[("llama", "H50"), "INVALID"] == 2 and codes.loc[("claude", "H50"), "VALID"] == 16


def test_a_rerun_writes_identical_files(run_dir):
    folder, items, results_dir = run_dir
    write_scores(folder, items, results_dir)
    first = {p.name: p.read_bytes() for p in [*results_dir.iterdir(), folder / "pairs.csv"]}
    write_scores(folder, items, results_dir)
    assert {p.name: p.read_bytes() for p in [*results_dir.iterdir(), folder / "pairs.csv"]} == first
    assert set(first) == {*PANEL_FILES, "pairs.csv"}


def test_main_says_so_and_exits_0_when_there_is_no_panel_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "PANEL_DIR", tmp_path / "panel")
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    score.main()
    assert capsys.readouterr().out == "score: no panel run yet\n" and not (tmp_path / "results").exists()


@pytest.fixture
def drawn(tmp_path, monkeypatch):
    """Draw an audit from a synthetic panel run into tmp_path and return the audit folder."""
    for name, folder in (("PANEL_DIR", "panel"), ("AUDIT_DIR", "audit"), ("RESULTS", "results")):
        monkeypatch.setattr(config, name, tmp_path / folder)
    monkeypatch.setattr(config, "BOOTSTRAP_REPLICATES", 50)
    ranked = make_panel(config.PANEL_DIR)
    monkeypatch.setattr(ultrafeedback, "load_ranked_pairs", lambda: (ranked, {}))
    audit.main()
    return config.AUDIT_DIR


def summarise(audit_dir):
    """Return the audit summary and per-pair table, scored against the panel run."""
    items = panel.panel_pairs(ultrafeedback.load_ranked_pairs()[0])
    pairs, _ = score.panel_results(config.PANEL_DIR, items, config.RESULTS)
    return score.audit_summary(*audit.read_labelled_audit(audit_dir), pairs, seed=0)


def test_the_audit_end_to_end_on_synthetic_labels(drawn):
    fill(drawn)
    s, table = summarise(drawn)
    p = s["precision"]
    assert p["precision"]["k"] == p["precision"]["n"] == config.N_FLIP_CHECK and p["lower_bound_above_half"]
    assert p["rejected_longer"]["n"] == config.N_FLIP_CHECK and p["ties"] == int(table.tie[table.part == "F"].sum())
    assert (table.majority == np.where(table.item_key.map(kind_of) == "rev", "R", "C")).all()
    authors = s["agreement"]["authors"]
    assert authors["pairwise"]["ivan~keshav"]["p"] == 1.0 and authors["fleiss_kappa"]["n_units"] == len(table)
    assert authors["bootstrap_95"]["gwet_ac1"]["replicates"] > 0
    assert s["majority_vs_judge"]["gemini"]["agreement"]["p"] == 1.0
    kinds = table.item_key.map(kind_of)
    claude = s["majority_vs_judge"]["claude"]["agreement"]
    assert (claude["n"], claude["k"]) == ((kinds != "pos").sum(), (kinds != "pos").sum() - (kinds == "split").sum())
    assert s["per_part"]["F"]["agrees_with_panel"]["p"] == 1.0 and s["per_part"]["A"]["pairs"] == config.N_ACTIVE
    assert s["pairs_by_part"] == {"F": config.N_FLIP_CHECK, "A": config.N_ACTIVE} and table.item_key.is_unique
    h50 = pd.Series(H50_PLAN, index=[f"uf:p{i + 10:04d}" for i in range(len(H50_PLAN))])
    tie = pd.Series([int(k[4:]) % 4 == 0 for k in h50.index], index=h50.index)
    truths = {"all_h50": (h50 == "rev").mean(), "nontie_h50": (h50[~tie] == "rev").mean()}
    for name, truth in truths.items():
        r = s["estimates"][name]
        assert r["n_pop"] == (len(h50) if name == "all_h50" else int((~tie).sum()))
        assert r["l_1"]["lo"] <= truth <= r["l_1"]["hi"] and r["l_star"]["lo"] <= truth <= r["l_star"]["hi"]
        assert r["l_1"]["width"] < r["l_0"]["width"]
    assert s["estimates"]["nontie_h50"]["n_labelled"] == int((~table.tie).sum())


def test_main_writes_every_result_byte_stable_once_every_label_is_back(drawn, capsys):
    fill(drawn)
    score.main()
    assert "results in" in capsys.readouterr().out
    written = [*config.RESULTS.iterdir(), config.PANEL_DIR / "pairs.csv"]
    assert {p.name for p in written} == {*PANEL_FILES, score.SUMMARY_FILE, score.PAIRS_FILE, "pairs.csv"}
    first = {p: p.read_bytes() for p in written}
    score.main()
    assert {p: p.read_bytes() for p in written} == first
    assert score.compute()[1] == {p: b.decode() for p, b in first.items() if p.parent == config.RESULTS}
    assert json.loads(first[config.RESULTS / score.SUMMARY_FILE])["pairs_by_part"]["F"] == config.N_FLIP_CHECK
    pairs = pd.read_csv(config.RESULTS / score.PAIRS_FILE)
    assert list(pairs.columns) == ["item_key", "part", "tie", "f", "pi", "cls", *config.AUTHORS, "majority"]


def test_main_refuses_missing_or_bad_labels_and_a_changed_panel_run(drawn):
    # the gate's cases are in test_audit.py; here main turns a refusal into a one-line exit and writes nothing
    with pytest.raises(SystemExit, match="not back yet"):
        score.main()
    fill(drawn, pick=lambda a, item_key, order: "tie")
    with pytest.raises(SystemExit, match="exactly A or B"):
        score.main()
    fill(drawn)
    key = pd.read_csv(drawn / "key" / "key.csv")
    key.assign(f=1 - key.f).to_csv(drawn / "key" / "key.csv", index=False)
    with pytest.raises(SystemExit, match="no longer matches"):
        score.main()
    assert not config.RESULTS.exists() and not (config.PANEL_DIR / "pairs.csv").exists()


def test_reproduce_skips_before_any_result_then_fails_on_a_changed_file(drawn, monkeypatch, capsys):
    fill(drawn)
    monkeypatch.setattr(audit_dpo.config, "REPO_ROOT", drawn.parent)
    assert reproduce.main() == 0 and capsys.readouterr().out == "experiment 1: no panel results yet\n"
    score.main()
    capsys.readouterr()
    assert reproduce.main() == 0
    names = [p.relative_to(drawn.parent) for p in score.compute()[1]]
    assert capsys.readouterr().out.splitlines() == [f"[same] {n}" for n in names] and len(names) == 8
    with open(config.RESULTS / "flips.csv", "a", encoding="utf-8") as f:
        f.write("p99,0\n")
    assert reproduce.main() == 1 and "[differs] results/flips.csv" in capsys.readouterr().out
    (drawn / "labels" / "wen.csv").unlink()
    assert reproduce.main() == 1 and capsys.readouterr().out.startswith("experiment 1: ")


def test_labels_are_coded_by_the_order_all_authors_share():
    o1, o2 = config.ORDERS
    key = pd.DataFrame({"id": ["x1", "x2", "x3", "x4"], "order": [o1, o1, o2, o2]})
    labels = {
        "ivan": {"x1": "A", "x2": "B", "x3": "A", "x4": "B"},
        "keshav": {"x1": "B", "x2": "B", "x3": "A", "x4": "A"},
        "wen": {"x1": "A", "x2": "A", "x3": "A", "x4": "A"},
    }
    codes = score.author_codes(key, labels)
    assert list(codes.ivan) == ["C", "R", "R", "C"] and list(codes.keshav) == ["R", "R", "R", "R"]
    assert list(codes.wen) == ["C", "C", "R", "R"] and list(codes.majority) == ["C", "R", "R", "R"]
