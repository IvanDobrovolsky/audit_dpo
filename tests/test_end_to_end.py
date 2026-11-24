"""Experiment 1 end to end on synthetic ranked pairs, with a fake judge; conftest.py blocks the network.

panel (a budget stop, a rerun, a HALT, a rerun) -> audit -> filled label sheets -> score.
"""

import csv
import json

import pandas as pd
import pytest
from test_panel import KEY, fake_judge, make_pairs, wrong_model

import audit_dpo.config
from audit_dpo import ultrafeedback
from experiment_01_judge_panel import audit, config, openrouter, panel, score

# By rank: E20 is ranks 0-19, the middle 20-49, H50 50-99.
H50_KINDS = ["rev"] * 12 + ["tie_rev"] * 3 + ["conf"] * 20 + ["pos"] * 10 + ["mute"] * 5
KINDS = ["conf"] * 18 + ["rev"] * 2 + ["conf"] * 30 + H50_KINDS
N_CALLS = 70 * 2 * 3


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Send everything to tmp_path and serve the synthetic pairs; return the posts and the transport in use."""
    for name in ("PANEL_DIR", "AUDIT_DIR", "RESULTS"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    for name, value in (("N_FLIP_CHECK", 6), ("N_ACTIVE", 8), ("BOOTSTRAP_REPLICATES", 20), ("WORKERS", 4)):
        monkeypatch.setattr(config, name, value)
    pairs = make_pairs(KINDS)
    monkeypatch.setattr(ultrafeedback, "load_ranked_pairs", lambda: (pairs, {}))
    posts, transport = [], [fake_judge([])]
    monkeypatch.setattr(openrouter, "read_api_key", lambda: KEY)
    monkeypatch.setattr(openrouter, "http_transport", lambda key: transport[0])
    return posts, transport


def run_the_panel(posts, transport, monkeypatch):
    """Stop at a small budget, continue, halt on a wrong served model, then finish."""
    monkeypatch.setattr(config, "BUDGET_USD", 0.0002)
    transport[0] = fake_judge(posts, cost=2e-6)
    assert panel.main() == 0 and 100 <= len(posts) < 120  # in-flight calls finish after the budget is reached
    first = len(posts)
    monkeypatch.setattr(config, "BUDGET_USD", 1.0)
    transport[0] = fake_judge(posts, wrong_model("gemini"), cost=2e-6)
    assert panel.main() == 1 and len(posts) > first
    transport[0] = fake_judge(posts, cost=2e-6)
    assert panel.main() == 0
    n_halt = sum(x["code"] == "HALT" for x in panel.read_lines(config.PANEL_DIR / "gemini.jsonl"))
    assert n_halt >= 1 and len(posts) == N_CALLS + n_halt  # only a halted job was sent twice
    assert len(set(posts)) == N_CALLS
    spent = sum(x["cost_usd"] for j in config.JUDGES for x in panel.read_lines(config.PANEL_DIR / f"{j}.jsonl"))
    assert spent == pytest.approx((len(posts) - n_halt) * 2e-6)  # a reply from the wrong model reports no cost


def label_sheets(audit_dir):
    """Fill each author's sheet as the fake judge would answer and save it under labels/."""
    (audit_dir / "labels").mkdir()
    for author in config.AUTHORS:
        with open(audit_dir / "sheets" / f"{author}.csv", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["label"] = "B" if "[[good]]" in r["response_B"] else "A"
        with open(audit_dir / "labels" / f"{author}.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=audit.SHEET_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)


def check_panel_results(pairs):
    """Check the flip list and the Q1 counts against the pair kinds."""
    flips = pd.read_csv(config.RESULTS / "flips.csv", dtype={"prompt_id": str})
    h50 = pairs[pairs.slice == audit_dpo.config.H50]
    assert sorted(flips.prompt_id) == sorted(h50.prompt_id[[k.endswith("rev") for k in H50_KINDS]])
    q1 = json.loads((config.RESULTS / "q1.json").read_text())
    assert q1["jobs"] == N_CALLS
    counts = {c: q1["q1"]["parts"][audit_dpo.config.H50]["all"][c]["k"] for c in panel.CLASSES}
    assert counts == {"Reversed": 15, "Confirmed": 20, "Contested": 10, "Missing": 5}
    assert q1["q1"]["parts"][audit_dpo.config.E20]["all"]["Reversed"]["k"] == 2


def test_experiment_1_end_to_end(study, monkeypatch, capsys):
    posts, transport = study
    with pytest.raises(SystemExit, match="not complete"):
        audit.main()
    run_the_panel(posts, transport, monkeypatch)
    with pytest.raises(SystemExit, match="not back yet"):
        score.main()
    audit.main()
    label_sheets(config.AUDIT_DIR)
    score.main()
    check_panel_results(make_pairs(KINDS))
    summary = json.loads((config.RESULTS / score.SUMMARY_FILE).read_text())
    assert summary["precision"]["precision"]["k"] == summary["precision"]["precision"]["n"] == config.N_FLIP_CHECK
    assert summary["pairs_by_part"] == {"F": config.N_FLIP_CHECK, "A": config.N_ACTIVE}
    files = [p for p in config.PANEL_DIR.parent.rglob("*") if p.is_file()]
    assert not any(KEY.encode() in p.read_bytes() for p in files)
    out = capsys.readouterr().out
    assert not any(word in out for word in ("Reversed", "Confirmed", "Contested", '"verdict"'))
