"""Experiment 1 end to end on a synthetic frame, with a fake judge; conftest.py blocks the network.

build_requests -> send_requests (two approval files, a kill and a resume) -> draw_audit -> filled label files ->
score_census -> wording_check -> score_audit.
"""

import csv
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from test_build_requests import CLEAN_GIT, make_items
from test_send_requests import approve
from test_wording_check import REWORDINGS

import audit_labels
import build_requests
import census_verdicts
import config
import draw_audit
import openrouter
import score_audit
import score_census
import send_requests
import wording_check
from audit_dpo import frame, pipeline

# By frame rank: E20 is ranks 0-19, the middle 20-49, H50 50-99.
H50_KINDS = ["rev"] * 12 + ["tie_rev"] * 3 + ["conf"] * 20 + ["pos"] * 10 + ["mute"] * 5
KINDS = ["conf"] * 18 + ["rev"] * 2 + ["conf"] * 30 + H50_KINDS
N_CENSUS = 70 * 6
KEY = "sk-or-v1-testkeynotreal0000"


def make_frame():
    """Return a 100-pair frame; the better answer holds [[good]], in UF-rejected for "rev" and "tie_rev" pairs."""
    rows = []
    for i, kind in enumerate(KINDS):
        good, bad = f"answer {i} [[good]]", f"answer {i} weak " + "y" * (i % 9)
        chosen, rejected = (bad, good) if kind in ("rev", "tie_rev") else (good, bad)
        if kind == "pos":
            chosen, rejected = f"answer {i} one", f"answer {i} two" + "z" * (i % 4)
        instruction = f"question {i}" + (" [[mute]]" if kind == "mute" else "")
        texts = {"instruction": instruction, "chosen_text": chosen, "rejected_text": rejected}
        scores = {"score_chosen": 8.0, "score_rejected": 8.0 if kind == "tie_rev" else 6.0 - i % 3}
        rows.append({"prompt_id": f"p{i:03d}", **texts, **scores})
    uf = pd.DataFrame(rows).assign(uf_row=range(len(rows)), identical_text=False)
    uf["lc"], uf["lr"] = uf.chosen_text.str.len(), uf.rejected_text.str.len()
    sel = pd.DataFrame({"prompt_id": uf.prompt_id, "learning_order": [f"0.{100 + i}1" for i in range(len(uf))]})
    expected = {"n_rows_raw": 100, "n_duplicated_ids": 0, "n_duplicated_rows": 0, "n_frame": 100}
    expected |= {"n_missing_from_selector": 0, "e20": 20, "h50": 50, "strata_expected": {}}
    return frame.build_frame(uf, frame.load_selector_df(sel), expected).frame


def slot(user, letter):
    return user.split(f"<response_{letter}>")[1].split(f"</response_{letter}>")[0]


def fake_judge(posts, kill_at):
    """Return a transport that picks the slot holding [[good]], else A; Llama cannot decide on [[mute]] pairs."""
    by_model = {j.model: name for name, j in config.JUDGES.items()}

    def post(data):
        posts.append(data)
        if len(posts) == kill_at[0]:
            (config.RUNS / "KILL").touch()
        body = json.loads(data)
        judge, user = by_model[body["model"]], body["messages"][0]["content"]
        text = "B" if "[[good]]" in slot(user, "B") else "A"
        text = "I cannot decide." if judge == "llama33" and "[[mute]]" in user else text
        pin = config.JUDGES[judge]
        reply = {"model": pin.returned_models[0], "provider": pin.returned_provider, "usage": {"cost": 2e-6}}
        return openrouter.Reply(200, {}, reply | {"choices": [{"message": {"content": text}}]})

    return post


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Send everything to tmp_path, serve the synthetic frame and the fake judge; return the posts and the kill point."""
    settings = {"RUNS": tmp_path / "runs", "RESULTS": tmp_path / "results", "REWORDINGS": REWORDINGS}
    settings |= {"N_FLIP_CHECK": 6, "N_ACTIVE": 8, "BOOTSTRAP_REPLICATES": 20}
    for name, value in settings.items():
        monkeypatch.setattr(config, name, value)
    fr = make_frame()
    monkeypatch.setattr(pipeline, "load_frame", lambda: (SimpleNamespace(frame=fr), {}))
    monkeypatch.setattr(pipeline, "git_state", lambda files=(): CLEAN_GIT)
    monkeypatch.setattr(build_requests, "census_items", make_items)
    monkeypatch.setattr(score_census, "uf_score_gaps", lambda: pd.Series(fr.gap.to_numpy(), index=fr.prompt_id))
    posts, kill_at = [], [None]
    monkeypatch.setattr(openrouter, "read_key", lambda: KEY)
    monkeypatch.setattr(openrouter, "http_transport", lambda key: fake_judge(posts, kill_at))
    monkeypatch.setattr(send_requests, "credits_fetch", lambda key: lambda: {})
    return posts, kill_at


def run_census(posts, kill_at):
    """Send the census under a small first cap, then under a second approval that a kill stops; then resume."""
    run_dir = config.RUNS / config.CENSUS_RUN
    approve(run_dir, "01.json", cap_usd=0.002)
    assert send_requests.main() == 0 and 0 < len(posts) < N_CENSUS
    approve(run_dir, "02.json", cap_usd=1.0)
    kill_at[0] = len(posts) + 100
    assert send_requests.main() == 0 and (config.RUNS / "KILL").exists()
    (config.RUNS / "KILL").unlink()
    assert send_requests.main() == 0 and len(posts) == len(set(posts)) == N_CENSUS
    stops = [c["reason"] for c in openrouter.read_jsonl(run_dir / "checkpoints.jsonl")]
    assert stops == ["cap", "stop_file", "done"]


def label_sheets(audit_dir):
    """Fill each author's sheet as the fake judge would answer and save it under labels/."""
    (audit_dir / "labels").mkdir()
    for author in config.AUTHORS:
        with open(audit_dir / "sheets" / f"{author}.csv", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["label"] = "B" if "[[good]]" in r["response_B"] else "A"
        with open(audit_dir / "labels" / f"{author}.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=draw_audit.SHEET_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)


def check_census_results(fr):
    """Check the flip list and the Q1 counts against the pair kinds."""
    flips = pd.read_csv(config.RESULTS / "flips.csv", dtype={"prompt_id": str})
    h50 = fr[fr.slice == "H50"]
    assert sorted(flips.prompt_id) == sorted(h50.prompt_id[[k.endswith("rev") for k in H50_KINDS]])
    q1 = json.loads((config.RESULTS / "q1.json").read_text())
    assert q1["census"]["complete"] and q1["census"]["requests"] == N_CENSUS
    counts = {c: q1["q1"]["parts"]["H50"]["all"][c]["k"] for c in census_verdicts.CLASSES}
    assert counts == {"Reversed": 15, "Confirmed": 20, "Contested": 10, "Missing": 5}
    assert q1["q1"]["parts"]["E20"]["all"]["Reversed"]["k"] == 2


def test_experiment_1_end_to_end(study, capsys):
    posts, kill_at = study
    assert build_requests.main() == 0
    run_census(posts, kill_at)
    with pytest.raises(SystemExit, match="not back yet"):
        score_census.main()
    draw_audit.main()
    audit_dir = config.RUNS / config.AUDIT_RUN
    label_sheets(audit_dir)
    score_census.main()
    check_census_results(make_frame())
    assert wording_check.main() == 0
    approve(config.RUNS / config.WORDING_RUN)
    assert wording_check.main() == 0
    n_audit = len(audit_labels.read_key(audit_dir))
    assert len(posts) == len(set(posts)) == N_CENSUS + n_audit * 12
    wording = json.loads((config.RESULTS / wording_check.RESULT).read_text())
    assert wording["alpha_across_prompts"]["all"]["value"] == 1.0
    score_audit.main()
    audit = json.loads((config.RESULTS / score_audit.SUMMARY_FILE).read_text())
    assert audit["precision"]["precision"]["k"] == audit["precision"]["precision"]["n"] == config.N_FLIP_CHECK
    assert audit["pairs_by_part"]["F"] == config.N_FLIP_CHECK and sum(audit["pairs_by_part"].values()) == n_audit
    files = [p for p in config.RUNS.parent.rglob("*") if p.is_file()]
    assert not any(KEY.encode() in p.read_bytes() for p in files)
    out = capsys.readouterr().out
    assert not any(word in out for word in ("Reversed", "Confirmed", "Contested"))
