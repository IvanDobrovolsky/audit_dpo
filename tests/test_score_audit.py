import csv
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_draw_audit import H50_PLAN, frame_of, letter, make_census

import config
import draw_audit
import score_audit
from audit_dpo import pipeline


@pytest.fixture
def audit(tmp_path, monkeypatch):
    """Draw an audit from a synthetic census into a temporary runs folder and return the audit folder."""
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "BOOTSTRAP_REPLICATES", 50)
    texts = make_census(config.RUNS)
    monkeypatch.setattr(pipeline, "load_frame", lambda: (SimpleNamespace(frame=frame_of(texts)), {}))
    draw_audit.main()
    return config.RUNS / config.AUDIT_RUN


def kind_of(item_key):
    return H50_PLAN[int(item_key[4:]) - 10]  # the synthetic census puts 10 E20 pairs first


def side_with_the_panel(author, kind, order):
    """Ivan and Keshav prefer UF-rejected exactly on the pairs all judges reverse; Wen always answers A."""
    return "A" if author == "wen" else letter("R" if kind == "rev" else "C", order)


def fill(audit_dir, pick=side_with_the_panel, edit=None):
    """Write each author's filled sheet to ``labels/``; ``edit(author, rows)`` may change the rows first."""
    key = pd.read_csv(audit_dir / "key" / "key.csv", dtype={"id": str}).set_index("id")
    (audit_dir / "labels").mkdir(exist_ok=True)
    for a in config.AUTHORS:
        with open(audit_dir / "sheets" / f"{a}.csv", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["label"] = pick(a, kind_of(key.item_key[r["id"]]), key[f"order_{a}"][r["id"]])
        if edit:
            edit(a, rows)
        with open(audit_dir / "labels" / f"{a}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=draw_audit.SHEET_COLUMNS)
            w.writeheader()
            w.writerows(rows)


def test_score_end_to_end_on_synthetic_labels(audit):
    fill(audit)
    s, table = score_audit.score_audit_run(audit, config.RUNS / config.CENSUS_RUN)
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


def test_main_writes_byte_stable_results(audit):
    fill(audit)
    score_audit.main()
    files = {n: (config.RESULTS / n).read_bytes() for n in (score_audit.SUMMARY_FILE, score_audit.PAIRS_FILE)}
    score_audit.main()
    assert {n: (config.RESULTS / n).read_bytes() for n in files} == files
    s = json.loads(files[score_audit.SUMMARY_FILE])
    assert s["audit_run_id"] == config.AUDIT_RUN and set(s["labels_sha256"]) == set(config.AUTHORS)
    pairs = pd.read_csv(config.RESULTS / score_audit.PAIRS_FILE)
    assert list(pairs.columns) == ["item_key", "part", "tie", "f", "pi", "cls", *config.AUTHORS, "majority"]


def blank_one(author, rows):
    if author == "keshav":
        rows[3]["label"] = " "


def test_refuses_missing_or_bad_labels_and_a_changed_census(audit):
    with pytest.raises(SystemExit, match="not back yet"):
        score_audit.main()
    fill(audit, edit=blank_one)
    with pytest.raises(SystemExit, match="1 rows need a label of exactly A or B"):
        score_audit.main()
    fill(audit, edit=lambda a, rows: rows.append(dict(rows[0])) if a == "wen" else None)
    with pytest.raises(SystemExit, match="missing, extra or repeated"):
        score_audit.main()
    for bad in ("tie", "a", " A"):
        fill(audit, pick=lambda a, kind, order, bad=bad: bad)
        with pytest.raises(SystemExit, match="exactly A or B"):
            score_audit.main()
    fill(audit)
    raw = config.RUNS / config.CENSUS_RUN / "raw.jsonl"
    raw.write_text(raw.read_text() + "\n")
    with pytest.raises(SystemExit, match="changed since the audit was drawn"):
        score_audit.main()
    assert not config.RESULTS.exists()


def test_main_says_so_and_exits_0_when_there_is_no_audit_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    score_audit.main()
    assert capsys.readouterr().out == "score_audit: no audit run yet\n" and not config.RESULTS.exists()


def test_labels_are_coded_by_each_authors_order():
    key = pd.DataFrame({"id": ["x1", "x2", "x3", "x4"], "order_ivan": ["o1", "o1", "o2", "o2"]})
    codes = score_audit.code_labels(key, {"ivan": {"x1": "A", "x2": "B", "x3": "A", "x4": "B"}})
    assert list(codes.ivan) == ["C", "R", "R", "C"]
