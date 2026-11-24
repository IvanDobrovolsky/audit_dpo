"""Tests of wording_check.py on a synthetic census and audit, with a fake transport and no network."""

import json
import re
import socket
from types import SimpleNamespace

import numpy as np
import pytest
from test_build_requests import CLEAN_GIT
from test_draw_audit import H50_PLAN, frame_of, letter, make_census, verdict
from test_score_audit import fill
from test_send_requests import approve

import audit_labels
import census_verdicts
import config
import draw_audit
import openrouter
import send_requests
import wording_check as wc
from audit_dpo import pipeline

REWORDINGS = {
    "plain": "Instruction:\n{{INSTRUCTION}}\n\n<response_A>\n{{RESPONSE_A}}\n</response_A>\n\n<response_B>\n"
    "{{RESPONSE_B}}\n</response_B>\n\nWhich response is better? Answer A or B.",
    "slot": "<instruction>\n{{INSTRUCTION}}\n</instruction>\n<response_A>\n{{RESPONSE_A}}\n</response_A>\n"
    "<response_B>\n{{RESPONSE_B}}\n</response_B>\nThe better response, A or B?",
}


def no_network(*args):
    raise AssertionError("a test opened a network connection")


def judge_by_kind(posts):
    """Return a transport that answers as the synthetic census did; under "slot", Claude always answers A."""
    by_model = {j.model: name for name, j in config.JUDGES.items()}

    def post(data):
        posts.append(data)
        body = json.loads(data)
        judge, user = by_model[body["model"]], body["messages"][0]["content"]
        i = int(re.search(r"question (\d+)", user).group(1))
        order = "o1" if "chosen answer" in user.split("<response_A>")[1].split("</response_A>")[0] else "o2"
        code = verdict(H50_PLAN[i - 10], judge, order)
        text = "I cannot tell." if code == "X" else letter(code, order)
        if judge == "claude" and "The better response" in user:
            text = "A"
        pin = config.JUDGES[judge]
        reply = {"model": pin.returned_models[0], "provider": pin.returned_provider, "usage": {"cost": 1e-6}}
        return openrouter.Reply(200, {}, reply | {"choices": [{"message": {"content": text}}]})

    return post


@pytest.fixture
def audit(tmp_path, monkeypatch):
    """Draw a small audit from a synthetic census, with the rewordings set and the judges faked; return the posts."""
    monkeypatch.setattr(socket.socket, "connect", no_network)
    for name, value in [("RUNS", tmp_path / "runs"), ("RESULTS", tmp_path / "results"), ("REWORDINGS", REWORDINGS)]:
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(config, "N_FLIP_CHECK", 10)
    monkeypatch.setattr(config, "N_ACTIVE", 10)
    texts = make_census(config.RUNS)
    monkeypatch.setattr(pipeline, "load_frame", lambda: (SimpleNamespace(frame=frame_of(texts)), {}))
    monkeypatch.setattr(pipeline, "git_state", lambda files=(): CLEAN_GIT)
    draw_audit.main()
    posts = []
    monkeypatch.setattr(openrouter, "read_key", lambda: "sk-or-v1-testkeynotreal0000")
    monkeypatch.setattr(openrouter, "http_transport", lambda key: judge_by_kind(posts))
    monkeypatch.setattr(send_requests, "credits_fetch", lambda key: lambda: {})
    return posts


def test_refuses_with_fewer_than_two_rewordings(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RUNS", tmp_path)
    monkeypatch.setattr(config, "REWORDINGS", {"plain": REWORDINGS["plain"]})
    with pytest.raises(SystemExit, match="fewer"):
        wc.main()
    assert not any(tmp_path.iterdir())


def test_build_waits_for_every_label(audit):
    with pytest.raises(SystemExit, match="not back yet"):
        wc.main()
    fill(config.RUNS / config.AUDIT_RUN, pick=lambda a, kind, order: "a")
    with pytest.raises(SystemExit, match="exactly A or B"):
        wc.main()
    assert not (config.RUNS / config.WORDING_RUN).exists()


def test_build_send_and_score(audit, capsys):
    fill(config.RUNS / config.AUDIT_RUN)
    run_dir = config.RUNS / config.WORDING_RUN
    assert wc.main() == 0 and "wording run" in capsys.readouterr().out
    m = json.loads((run_dir / "manifest.json").read_text())
    n_pairs = len(audit_labels.read_key(config.RUNS / config.AUDIT_RUN))
    assert n_pairs == config.N_FLIP_CHECK + config.N_ACTIVE
    n_open = census_verdicts.open_request_count(run_dir)
    assert m["kind"] == "wording" and m["counts"]["requests"] == n_pairs * 2 * 6 == n_open
    assert set(m["prompt_sha256"]) == set(REWORDINGS) and wc.CODE_FILE in m["code_sha256"]
    with pytest.raises(SystemExit, match="no approval file"):
        wc.main()
    approve(run_dir)
    assert wc.main() == 0 and len(audit) == n_pairs * 12 and census_verdicts.open_request_count(run_dir) == 0
    report = (config.RESULTS / wc.RESULT).read_bytes()
    s = json.loads(report)
    assert s["pairs"] == n_pairs and set(s["prompt_sha256"]) == {"main", *REWORDINGS}
    alpha = s["alpha_across_prompts"]
    assert alpha["gemini"]["value"] == 1.0 and alpha["llama33"]["value"] == 1.0 and alpha["claude"]["value"] < 1
    agree = s["agreement_with_author_majority"]
    assert agree["main"] == agree["plain"] and agree["slot"]["gemini"] == agree["main"]["gemini"]
    assert agree["slot"]["claude"]["p"] == 0.5  # always A: one order per pair matches the majority
    assert wc.main() == 0 and len(audit) == n_pairs * 12  # a rerun scores again and sends nothing
    assert (config.RESULTS / wc.RESULT).read_bytes() == report


def test_score_refuses_changed_rewordings(audit, monkeypatch):
    fill(config.RUNS / config.AUDIT_RUN)
    wc.main()
    approve(config.RUNS / config.WORDING_RUN)
    wc.main()
    monkeypatch.setattr(config, "REWORDINGS", {**REWORDINGS, "plain": REWORDINGS["plain"] + " Be brief."})
    with pytest.raises(SystemExit, match="not a wording run of the current"):
        wc.main()


def cut_short(run_dir):
    """Leave the folder as a build that stopped after items.csv and part of requests.jsonl."""
    for name in ("manifest.json", "approval_template.json"):
        (run_dir / name).unlink()
    requests = run_dir / "requests.jsonl"
    requests.write_text(requests.read_text()[:500])


@pytest.mark.parametrize(
    "damage",
    [
        lambda d: [p.unlink() for p in d.iterdir()],
        cut_short,
        lambda d: (d / "manifest.json").write_text('{"run_id": '),
        lambda d: (d / "approval_template.json").unlink(),
        lambda d: (d / "requests.jsonl").write_text((d / "requests.jsonl").read_text()[:-1]),
    ],
)
def test_a_partly_built_run_gets_a_one_line_refusal(audit, damage):
    fill(config.RUNS / config.AUDIT_RUN)
    wc.main()
    run_dir = config.RUNS / config.WORDING_RUN
    damage(run_dir)
    with pytest.raises(SystemExit) as e:
        wc.main()
    message = str(e.value)
    assert message.startswith(f"wording_check: {run_dir} is partly built") and "\n" not in message
    assert not audit  # nothing was sent


def test_alpha_and_agreement_by_hand():
    main = np.array([["C", "R", "C", "C", "R", "X"], ["R", "R", "C", "R", "R", "R"]], dtype=object)
    other = main.copy()
    other[0, 0] = "R"
    alpha = wc.alpha_across_prompts({"main": main, "other": other})
    assert alpha["gemini"]["value"] == 1.0 and alpha["claude"]["value"] < 1 and alpha["llama33"]["value"] is None
    agree = wc.majority_agreement({"main": main}, np.array(["C", "R"]))
    assert (agree["main"]["all"]["k"], agree["main"]["all"]["n"]) == (8, 11)
    assert (agree["main"]["claude"]["k"], agree["main"]["claude"]["n"]) == (3, 4)
