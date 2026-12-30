"""The panel end to end with fake judges: judge (a stop, a rerun), audit, labels, score, then the reproduce checks."""

import json

import httpx
import pandas as pd
import pytest
from test_audit import CLASS_WORDS, fill
from test_panel import fake_judges, make_pairs

import audit_dpo.config
from audit_dpo import reproduce
from audit_dpo.panel import audit, config, judge, score

H50_KINDS = ["rev"] * 12 + ["conf"] * 20 + ["pos"] * 10 + ["split"] * 4 + ["mute"] * 4
KINDS = ["conf"] * 18 + ["rev"] * 2 + ["conf"] * 30 + H50_KINDS  # E20 is ranks 0-19, H50 50-99
RESULT_FILES = ["panel_summary.json", "panel_reliability.json", "panel_audit.json", "panel_difficulty_bins.csv"]


@pytest.fixture
def study(panel_env, monkeypatch):
    """Serve the synthetic pairs, with a 14-pair audit and a short bootstrap."""
    for name, value in (("N_FLIP_CHECK", 6), ("N_AUDIT", 14), ("BOOTSTRAP_REPLICATES", 20)):
        monkeypatch.setattr(config, name, value)
    panel_env.append(make_pairs(KINDS))


def test_the_panel_end_to_end(study, monkeypatch, logs):
    no_credit = httpx.Response(402, text="Insufficient credits")
    fake_judges(monkeypatch, lambda name, user: no_credit if name == "llama" else None)
    with pytest.raises(SystemExit, match="HTTP 402"):
        judge.main()
    posts = fake_judges(monkeypatch)
    judge.main()
    assert all(len(judge.done_jobs(judge.read_answers(j))) == 70 * 2 for j in config.JUDGES) and posts
    audit.main()
    assert list(audit.checks().values()) == [True] * 4
    logs()
    with pytest.raises(SystemExit, match="annotations/ is not complete"):
        score.main()
    assert not any(word in "\n".join(logs()) for word in CLASS_WORDS)  # nothing is shown before the labels
    fill()
    score.main()
    results = audit_dpo.config.RESULTS
    assert sorted(p.name for p in results.iterdir()) == sorted(RESULT_FILES)
    for name, data in score.outputs()[1].items():
        config.TABLES[name].write_bytes(data)  # published and pinned
    flips = pd.read_parquet(config.TABLES["pairs.parquet"]).query("flip == 1")
    h50 = make_pairs(KINDS).query(f"slice == '{audit_dpo.config.H50}'")
    assert list(flips.prompt_id) == list(h50.prompt_id[[k == "rev" for k in H50_KINDS]])
    summary = json.loads((results / "panel_audit.json").read_text())
    assert summary["precision"]["precision"]["k"] == summary["precision"]["precision"]["n"] == 6
    assert summary["pairs_by_part"] == {"F": 6, "A": 8}
    reliability = json.loads((results / "panel_reliability.json").read_text())
    assert [reliability["audit"][f"part_{p}"]["authors"]["n_units"] for p in "FA"] == [6, 8]
    checks = reproduce.compare(reproduce.panel_outputs())
    assert sorted(p.name for p in checks) == sorted([*RESULT_FILES, "pairs.parquet", "audit.parquet"])
    assert all(checks.values())
    config.TABLES["pairs.parquet"].write_bytes(b"not the table")
    assert reproduce.compare(reproduce.panel_outputs())[config.TABLES["pairs.parquet"]] is False
    sheet = config.LABELS / "rater2.csv"
    sheet.write_text(sheet.read_text(encoding="utf-8").replace("answer", "answers", 1), encoding="utf-8")
    key = pd.read_csv(config.LABELS / "audit_draw.csv", dtype=str)
    key.assign(part=key.part.replace({"F": "A", "A": "F"})).to_csv(config.LABELS / "audit_draw.csv", index=False)
    found = {path.name: same for path, same in audit.checks().items()}
    assert found == {"audit_draw.csv": False, "rater1.csv": True, "rater2.csv": False, "rater3.csv": True}
