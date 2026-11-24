"""Tests of wording.py on a synthetic panel run and audit, with a fake judge; conftest.py blocks the network."""

import json
import re

import numpy as np
import pytest
from test_audit import H50_PLAN, fill, make_panel, verdict
from test_panel import letter

from audit_dpo import ultrafeedback
from experiment_01_judge_panel import audit, config, openrouter, panel, wording

REWORDINGS = {
    "plain": "Instruction:\n{{INSTRUCTION}}\n\n<response_A>\n{{RESPONSE_A}}\n</response_A>\n\n<response_B>\n"
    "{{RESPONSE_B}}\n</response_B>\n\nWhich response is better? Answer A or B.",
    "slot": "<instruction>\n{{INSTRUCTION}}\n</instruction>\n<response_A>\n{{RESPONSE_A}}\n</response_A>\n"
    "<response_B>\n{{RESPONSE_B}}\n</response_B>\nThe better response, A or B?",
}
KEY = "sk-or-v1-testkeynotreal0000"


def judge_by_kind(posts):
    """Return a transport that answers as the synthetic panel run did; under "slot", Claude always answers A."""
    by_model = {j.model: name for name, j in config.JUDGES.items()}

    def post(body):
        posts.append(json.dumps(body, sort_keys=True))
        judge, user = by_model[body["model"]], body["messages"][0]["content"]
        i = int(re.search(r"question (\d+)", user).group(1))
        order = config.ORDERS[0 if "chosen answer" in user.split("<response_A>")[1].split("</response_A>")[0] else 1]
        code = verdict(H50_PLAN[i - 10], judge, order)
        text = "I cannot tell." if code == "X" else letter(code, order)
        if judge == "claude" and "The better response" in user:
            text = "A"
        pin = config.JUDGES[judge]
        reply = {"model": pin.returned_models[0], "provider": pin.returned_provider, "usage": {"cost": 1e-6}}
        return openrouter.Reply(200, reply | {"choices": [{"message": {"content": text}}]})

    return post


@pytest.fixture
def posts(tmp_path, monkeypatch):
    """Draw a small audit from a synthetic panel run, with the rewordings set and the judges faked; return the posts."""
    for name in ("PANEL_DIR", "AUDIT_DIR", "WORDING_DIR", "RESULTS"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    for name, value in (("REWORDINGS", REWORDINGS), ("N_FLIP_CHECK", 10), ("N_ACTIVE", 10), ("MAX_WAIT_S", 0)):
        monkeypatch.setattr(config, name, value)
    ranked = make_panel(config.PANEL_DIR)
    monkeypatch.setattr(ultrafeedback, "load_ranked_pairs", lambda: (ranked, {}))
    audit.main()
    sent = []
    monkeypatch.setattr(openrouter, "read_api_key", lambda: KEY)
    monkeypatch.setattr(openrouter, "http_transport", lambda key: judge_by_kind(sent))
    return sent


def test_refuses_with_fewer_than_two_rewordings(posts, monkeypatch):
    monkeypatch.setattr(config, "REWORDINGS", {"plain": REWORDINGS["plain"]})
    with pytest.raises(SystemExit, match="fewer"):
        wording.main()
    assert not config.WORDING_DIR.exists() and not posts


def test_waits_for_every_label(posts):
    with pytest.raises(SystemExit, match="not back yet"):
        wording.main()
    fill(config.AUDIT_DIR, pick=lambda a, item_key, order: "a")
    with pytest.raises(SystemExit, match="exactly A or B"):
        wording.main()
    assert not config.WORDING_DIR.exists() and not posts


def test_send_and_score(posts, capsys):
    fill(config.AUDIT_DIR)
    assert wording.main() == 0
    n_pairs = len(audit.read_audit_key(config.AUDIT_DIR))
    assert n_pairs == config.N_FLIP_CHECK + config.N_ACTIVE and len(posts) == len(set(posts)) == n_pairs * 12
    lines = list(panel.read_lines(config.WORDING_DIR / "claude.jsonl"))
    assert {x["prompt"] for x in lines} == set(REWORDINGS)
    assert list(lines[0])[:4] == ["item_key", "order", "prompt", "attempt"]
    assert "complete claude" in capsys.readouterr().out
    report = (config.RESULTS / wording.RESULT).read_bytes()
    s = json.loads(report)
    assert s["pairs"] == n_pairs and s["prompts"] == ["main", *sorted(REWORDINGS)]
    alpha = s["alpha_across_prompts"]
    assert alpha["gemini"]["value"] == 1.0 and alpha["llama"]["value"] == 1.0 and alpha["claude"]["value"] < 1
    agree = s["agreement_with_author_majority"]
    assert agree["main"] == agree["plain"] and agree["slot"]["gemini"] == agree["main"]["gemini"]
    assert agree["slot"]["claude"]["p"] == 0.5  # always A: one order per pair matches the majority
    assert wording.main() == 0 and len(posts) == n_pairs * 12  # a rerun scores again and sends nothing
    assert (config.RESULTS / wording.RESULT).read_bytes() == report
    assert wording.compute() == {config.RESULTS / wording.RESULT: report.decode()}


def test_stops_at_its_budget_and_continues_on_a_rerun(posts, monkeypatch):
    fill(config.AUDIT_DIR)
    monkeypatch.setattr(config, "WORDING_BUDGET_USD", 5e-6)
    monkeypatch.setattr(config, "WORKERS", 1)
    assert wording.main() == 0 and 5 <= len(posts) < 12 and not (config.RESULTS / wording.RESULT).exists()
    monkeypatch.setattr(config, "WORDING_BUDGET_USD", 1)
    assert wording.main() == 0 and len(posts) == len(set(posts)) == 20 * 12
    assert (config.RESULTS / wording.RESULT).exists()


def test_alpha_and_agreement_by_hand():
    main = np.array([["C", "R", "C", "C", "R", "X"], ["R", "R", "C", "R", "R", "R"]], dtype=object)
    other = main.copy()
    other[0, 0] = "R"
    alpha = wording.alpha_across_prompts({"main": main, "other": other})
    assert alpha["gemini"]["value"] == 1.0 and alpha["claude"]["value"] < 1 and alpha["llama"]["value"] is None
    agree = wording.majority_agreement({"main": main}, np.array(["C", "R"]))
    assert (agree["main"]["all"]["k"], agree["main"]["all"]["n"]) == (8, 11)
    assert (agree["main"]["claude"]["k"], agree["main"]["claude"]["n"]) == (3, 4)
