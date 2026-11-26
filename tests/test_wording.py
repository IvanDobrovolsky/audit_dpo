"""Tests of wording.py on a fake panel run and audit: the rewordings are sent, logged under their names and scored."""

import json

import httpx
import numpy as np
import pytest
from test_audit import fill
from test_panel import fake_judges, make_pairs, reply

from experiment_01_judge_panel import audit, config, panel, wording

REWORDINGS = {
    "plain": "Instruction:\n{{INSTRUCTION}}\n\n<response_A>\n{{RESPONSE_A}}\n</response_A>\n\n<response_B>\n"
    "{{RESPONSE_B}}\n</response_B>\n\nWhich response is better? Answer A or B.",
    "slot": "<instruction>\n{{INSTRUCTION}}\n</instruction>\n<response_A>\n{{RESPONSE_A}}\n</response_A>\n"
    "<response_B>\n{{RESPONSE_B}}\n</response_B>\nThe better response, A or B?",
}


@pytest.fixture
def posts(exp1, monkeypatch):
    """Run the fake panel and draw a 10-pair audit; then fake judges where Claude always answers A under "slot"."""
    for name, value in (("REWORDINGS", REWORDINGS), ("N_FLIP_CHECK", 4), ("N_AUDIT", 10)):
        monkeypatch.setattr(config, name, value)
    exp1.append(make_pairs())
    fake_judges(monkeypatch)
    panel.main()
    audit.main()
    return fake_judges(monkeypatch, lambda j, user: reply(j, "A") if j == "claude" and "The better" in user else None)


def test_refuses_without_two_rewordings_and_waits_for_every_label(posts, monkeypatch):
    with pytest.raises(SystemExit, match="labels/ is not complete"):
        wording.main()
    monkeypatch.setattr(config, "REWORDINGS", {"plain": REWORDINGS["plain"]})
    with pytest.raises(SystemExit, match="needs the two rewordings"):
        wording.main()
    assert posts == []


def test_sends_logs_and_scores_the_rewordings_and_a_rerun_sends_nothing(posts, logs):
    fill()
    wording.main()
    assert len(posts) == len({json.dumps(p) for p in posts}) == 10 * 2 * 2 * 3
    reworded = panel.read_answers("claude").query("prompt != 'main'")
    assert reworded.prompt.value_counts().to_dict() == {"plain": 20, "slot": 20}
    assert "claude: 40 of 40 jobs done" in "\n".join(logs())
    report = json.loads((config.RESULTS / "wording.json").read_text())
    assert report["prompts"] == ["main", "plain", "slot"] and report["pairs"] == 10
    alpha = report["alpha_across_prompts"]
    assert alpha["gemini"]["value"] == 1.0 and alpha["claude"]["value"] < 1
    agree = report["agreement_with_author_majority"]
    assert agree["main"] == agree["plain"] and agree["slot"]["gemini"] == agree["main"]["gemini"]
    assert agree["slot"]["claude"]["p"] == 0.5  # always A: one order of each pair matches the majority
    stable = {p: {k: (s[k]["k"], s[k]["n"]) for k in s} for p, s in report["flip_check_stability"].items()}
    assert stable["main"] == stable["plain"] == {"all_six": (4, 4), "most_valid": (4, 4)}
    assert stable["slot"] == {"all_six": (0, 4), "most_valid": (4, 4)}  # Claude's A keeps one order on UF-chosen
    written = (config.RESULTS / "wording.json").read_bytes()
    wording.main()
    assert len(posts) == 120 and (config.RESULTS / "wording.json").read_bytes() == written
    assert wording.result_files() == {"wording.json": written.decode()}


def test_writes_nothing_while_a_rewording_job_has_failed(posts, monkeypatch):
    fill()
    busy = httpx.Response(503, text="busy")
    fake_judges(monkeypatch, lambda j, user: busy if j == "llama" and "The better" in user else None)
    with pytest.raises(SystemExit, match=r"not complete \(prompt slot\)"):
        wording.main()
    assert not (config.RESULTS / "wording.json").exists()


def test_alpha_and_agreement_by_hand():
    main = np.array([["C", "R", "C", "C", "R", "X"], ["R", "R", "C", "R", "R", "R"]], dtype=object)
    other = main.copy()
    other[0, 0] = "R"
    alpha = wording.alpha_across_prompts({"main": main, "other": other})
    assert alpha["gemini"]["value"] == 1.0 and alpha["claude"]["value"] < 1 and alpha["llama"]["value"] is None
    agree = wording.majority_agreement({"main": main}, np.array(["C", "R"]))
    assert (agree["main"]["all"]["k"], agree["main"]["all"]["n"]) == (8, 11)
    assert (agree["main"]["claude"]["k"], agree["main"]["claude"]["n"]) == (3, 4)
    stable = wording.flip_check_stability({"main": main}, np.array([True, True]))["main"]
    assert (stable["all_six"]["k"], stable["most_valid"]["k"], stable["most_valid"]["n"]) == (0, 1, 2)
