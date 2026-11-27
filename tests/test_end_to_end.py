"""Experiment 1 end to end with fake judges: panel (a stop, a rerun) -> audit -> labels -> score -> reproduce."""

import json

import httpx
import pandas as pd
import pytest
from test_audit import CLASS_WORDS, fill
from test_panel import fake_judges, make_pairs

import audit_dpo.config
from experiment_01_judge_panel import audit, config, panel, reproduce, score

H50_KINDS = ["rev"] * 12 + ["conf"] * 20 + ["pos"] * 10 + ["split"] * 4 + ["mute"] * 4
KINDS = ["conf"] * 18 + ["rev"] * 2 + ["conf"] * 30 + H50_KINDS  # E20 is ranks 0-19, H50 50-99
RESULT_FILES = ["summary.json", "reliability.json", "audit.json"]
TABLE_LINES = [f"[same] auditdpo/panel/{n}" for n in ["pairs.parquet", "audit.parquet"]]
AUDIT_LINES = [
    f"[same] experiment_01_judge_panel/labelling/{n}"
    for n in ["audit_draw.csv", "rater1.csv", "rater2.csv", "rater3.csv"]
]


@pytest.fixture
def study(exp1, monkeypatch):
    """Serve the synthetic pairs, with a 14-pair audit and a short bootstrap."""
    for name, value in (("N_FLIP_CHECK", 6), ("N_AUDIT", 14), ("BOOTSTRAP_REPLICATES", 20)):
        monkeypatch.setattr(config, name, value)
    exp1.append(make_pairs(KINDS))


def test_experiment_1_end_to_end(study, monkeypatch, logs):
    no_credit = httpx.Response(402, text="Insufficient credits")
    fake_judges(monkeypatch, lambda judge, user: no_credit if judge == "llama" else None)
    with pytest.raises(SystemExit, match="HTTP 402"):
        panel.main()
    posts = fake_judges(monkeypatch)
    panel.main()
    assert all(len(panel.done_jobs(panel.read_answers(j))) == 70 * 2 for j in config.JUDGES) and posts
    missing = [f"[missing] experiment_01_judge_panel/{f}" for f in ("labelling/audit_draw.csv", "results/summary.json")]
    out = "\n".join(logs()) if reproduce.main() == 1 else ""
    assert all(line in out for line in missing)
    audit.main()
    logs()
    assert reproduce.main() == 1 and logs() == [*AUDIT_LINES, missing[1]]
    with pytest.raises(SystemExit, match="labelling/ is not complete"):
        score.main()
    assert not any(word in "\n".join(logs()) for word in CLASS_WORDS)  # nothing is shown before the labels
    fill()
    score.main()
    assert sorted(p.name for p in config.RESULTS.iterdir()) == sorted(RESULT_FILES)
    for name, data in score.outputs()[1].items():
        config.TABLES[name].write_bytes(data)  # published and pinned
    flips = pd.read_parquet(config.TABLES["pairs.parquet"]).query("flip == 1")
    h50 = make_pairs(KINDS).query(f"slice == '{audit_dpo.config.H50}'")
    assert list(flips.prompt_id) == list(h50.prompt_id[[k == "rev" for k in H50_KINDS]])
    summary = json.loads((config.RESULTS / "audit.json").read_text())
    assert summary["precision"]["precision"]["k"] == summary["precision"]["precision"]["n"] == 6
    assert summary["pairs_by_part"] == {"F": 6, "A": 8}
    reliability = json.loads((config.RESULTS / "reliability.json").read_text())
    assert [reliability["audit"][f"part_{p}"]["authors"]["n_units"] for p in "FA"] == [6, 8]
    logs()
    assert reproduce.main() == 0
    assert logs() == [
        *AUDIT_LINES,
        *(f"[same] experiment_01_judge_panel/results/{n}" for n in RESULT_FILES),
        *TABLE_LINES,
    ]
    config.TABLES["pairs.parquet"].write_bytes(b"not the table")
    assert reproduce.main() == 1 and "[differs] auditdpo/panel/pairs.parquet" in "\n".join(logs())
    sheet = config.LABELS / "rater2.csv"
    sheet.write_text(sheet.read_text(encoding="utf-8").replace("answer", "answers", 1), encoding="utf-8")
    key = pd.read_csv(config.LABELS / "audit_draw.csv", dtype=str)
    key.assign(part=key.part.replace({"F": "A", "A": "F"})).to_csv(config.LABELS / "audit_draw.csv", index=False)
    out = "\n".join(logs()) if reproduce.main() == 1 else ""
    assert (
        "[differs] experiment_01_judge_panel/labelling/rater2.csv" in out
        and "[same] experiment_01_judge_panel/labelling/rater1.csv" in out
    )
    assert "[differs] experiment_01_judge_panel/labelling/audit_draw.csv" in out


def test_reproduce_skips_folders_and_flags_a_results_file_no_script_writes(exp1, monkeypatch):
    monkeypatch.setattr(score, "outputs", lambda: ({"summary.json": "{}\n"}, {"pairs.parquet": b"t"}))
    config.RESULTS.mkdir()
    (config.RESULTS / "summary.json").write_text("{}\n")
    (config.RESULTS / "figures").mkdir()
    config.TABLES["pairs.parquet"].write_bytes(b"t")
    results = "experiment_01_judge_panel/results/"
    assert reproduce.result_checks() == {f"{results}summary.json": True, "auditdpo/panel/pairs.parquet": True}
    (config.RESULTS / "old.csv").write_text("")
    assert reproduce.result_checks()[f"{results}old.csv"] is False
