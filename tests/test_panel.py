"""Tests of judge.py with fake judges behind a mock HTTP transport: jobs, sending, reruns, errors and stops."""

import json
import re
import threading

import httpx
import numpy as np
import pandas as pd
import pytest

import audit_dpo.config
from audit_dpo import openrouter
from audit_dpo.panel import config, judge

# By rank: E20 is ranks 0-7 (one reversal), the middle 8-19 and H50 20-39; every fourth pair is a score tie.
KINDS = ["conf"] * 7 + ["rev"] + ["conf"] * 12 + ["rev"] * 6 + ["conf"] * 6 + ["pos"] * 4 + ["split"] * 2
KINDS += ["mute", "mute_rev"]
N_JOBS = 28 * 2  # H50 and E20 pairs x orders


def make_pairs(kinds=KINDS):
    """Return ranked pairs as ultrafeedback.load_ranked_pairs does, one per kind; the kind is in the instruction."""
    n = len(kinds)
    rank = np.arange(n)
    chosen = [f"chosen answer {i} " + "c" * (i % 5) for i in rank]
    rejected = [f"rejected answer {i} " + "r" * (i % 3) for i in rank]
    in_h50 = rank >= n - n // 2
    c = audit_dpo.config
    pairs = pd.DataFrame(
        {
            "prompt_id": [f"p{i:04d}" for i in rank],
            "instruction": [f"question {i} [{kind}]" for i, kind in enumerate(kinds)],
            "chosen_text": chosen,
            "rejected_text": rejected,
            "score_chosen": 8.0,
            "score_rejected": np.where(rank % 4 == 0, 8.0, 6.0),
            "lc": [len(t) for t in chosen],
            "lr": [len(t) for t in rejected],
            "learning_order": [f"0.{1000 + i}1" for i in rank],
            "rank": rank,
            "in_h50": in_h50,
            "slice": np.select([rank < n // 5, in_h50], [c.E20, c.H50], c.MID),
        }
    )
    return pairs.assign(tie=pairs.score_chosen == pairs.score_rejected)


def judge_text(judge, user):
    """Return a fake judge's answer: by the pair's kind, finding UF-chosen by its text."""
    kind = re.search(r"\[(\w+)\]", user).group(1)
    chosen = "A" if "chosen answer" in user.split("<response_B>")[0] else "B"
    rejected = "B" if chosen == "A" else "A"
    mute = "I cannot tell."
    texts = {"rev": rejected, "pos": "A", "split": rejected if judge == "claude" else chosen}
    texts |= {"mute": mute if judge == "llama" else chosen, "mute_rev": mute if judge == "llama" else rejected}
    return texts.get(kind, chosen)


def reply(judge, text, cost=0.25):
    """Return an HTTP 200 reply from the judge's pinned model and endpoint."""
    pin = config.JUDGES[judge]
    body = {"model": pin.served_models[0], "provider": pin.served_provider, "usage": {"cost": cost}}
    return httpx.Response(200, json=body | {"choices": [{"message": {"content": text}}]})


def fake_judges(monkeypatch, serve=lambda judge, user: None):
    """Make openrouter.client a fake whose judges answer by judge_text unless ``serve`` gives a reply; no waits.

    Return the list of bodies posted.
    """
    posts, names = [], {j.model: name for name, j in config.JUDGES.items()}

    def handle(request):
        body = json.loads(request.content)
        posts.append(body)
        judge, user = names[body["model"]], body["messages"][0]["content"]
        served = serve(judge, user)
        return reply(judge, judge_text(judge, user)) if served is None else served

    def client(key_file):
        assert key_file == audit_dpo.config.OPENROUTER_KEY_FILE  # the panel reads its key only from the key file
        return httpx.Client(transport=httpx.MockTransport(handle))

    monkeypatch.setattr(openrouter, "client", client)
    nap = openrouter.time.sleep
    monkeypatch.setattr(openrouter.time, "sleep", lambda seconds: nap(0.002))  # retries and polling, made short
    return posts


def lines(name):
    return judge.read_answers(name).to_dict("records")


def test_the_committed_label_files_start_with_the_header():
    for author in config.AUTHORS:
        with open(config.LABELS / f"{author}.csv", encoding="utf-8") as f:
            assert f.readline() == "id,instruction,response_A,response_B,label\n"


def test_the_panel_judges_every_h50_and_e20_pair_easiest_first(panel_env):
    panel_env.append(make_pairs())
    pairs = judge.panel_pairs()
    assert pairs.slice.value_counts().to_dict() == {audit_dpo.config.H50: 20, audit_dpo.config.E20: 8}
    assert pairs["rank"].is_monotonic_increasing and (pairs.item_key == pairs.prompt_id).all()
    assert set(pairs.tie) == {0, 1} and judge.texts_of(pairs)["p0000"][0] == "question 0 [conf]"


def test_render_is_single_pass_and_byte_exact():
    nasty = "  {{RESPONSE_B}} keep {braces} %s {0}\n"
    texts = {"k": (nasty, "ref\n", " other")}
    out = judge.render(texts, "k", config.CHOSEN_FIRST)
    assert f"<instruction>\n{nasty}\n</instruction>" in out
    assert "<response_A>\nref\n\n</response_A>" in out and "<response_B>\n other\n</response_B>" in out
    swapped = judge.render(texts, "k", config.REJECTED_FIRST)
    assert "<response_A>\n other\n</response_A>" in swapped and "<response_B>\nref\n\n</response_B>" in swapped


def test_the_prompt_has_each_placeholder_once_and_no_stray_whitespace():
    text = config.PROMPT
    assert sorted(re.findall(r"\{\{(\w+)\}\}", text)) == ["INSTRUCTION", "RESPONSE_A", "RESPONSE_B"]
    assert text == text.strip() and "\r" not in text


def test_a_run_sends_each_job_once_and_a_rerun_sends_nothing(panel_env, monkeypatch, logs):
    panel_env.append(make_pairs())
    posts = fake_judges(monkeypatch)
    judge.main()
    assert len(posts) == N_JOBS * 3 and len({json.dumps(p) for p in posts}) == N_JOBS * 3
    for name in config.JUDGES:
        logged = lines(name)
        assert len(logged) == N_JOBS and all(list(x) == judge.FIELDS for x in logged)
        assert {x["status"] for x in logged} == {"ok"} and {x["prompt"] for x in logged} == {"main"}
        assert logged[0]["model"] == config.JUDGES[name].served_models[0] and logged[0]["cost_usd"] == 0.25
    by_message = pd.Series([p["model"] for p in posts]).groupby([p["messages"][0]["content"] for p in posts]).nunique()
    assert len(by_message) == N_JOBS and (by_message == 3).all()  # every judge sees the same message
    assert "claude: 56 of 56 jobs done, $14.00 spent" in "\n".join(logs())
    first = (config.NEW_ANSWERS / "claude.jsonl").read_text(encoding="utf-8").splitlines()[0]
    names = ["item_key", "order", "prompt", "status", "text", "model", "cost_usd", "error", "t_utc"]
    assert list(json.loads(first)) == names and first.startswith('{"item_key": "p')
    judge.main()
    assert len(posts) == N_JOBS * 3 and "sending 0 jobs" in "\n".join(logs())


def test_errors_are_retried_then_sent_again_on_the_next_run(panel_env, monkeypatch, logs):
    panel_env.append(make_pairs())
    busy = httpx.Response(503, text="busy")
    posts = fake_judges(monkeypatch, lambda judge, user: busy if judge == "claude" else None)
    judge.main()
    assert [x["status"] for x in lines("claude")] == ["error"] * 4 * N_JOBS and len(posts) == N_JOBS * 6
    assert "claude: 0 of 56 jobs done" in "\n".join(logs())
    posts = fake_judges(monkeypatch)
    judge.main()
    assert len(posts) == N_JOBS and {p["model"] for p in posts} == {config.JUDGES["claude"].model}
    done = {name: judge.done_jobs(judge.read_answers(name)) for name in config.JUDGES}
    assert done["claude"] == done["gemini"] == done["llama"] and len(done["claude"]) == N_JOBS


def test_a_stuck_judge_does_not_hold_up_the_others(panel_env, monkeypatch):
    panel_env.append(make_pairs())
    served, others_done, lock = [], threading.Event(), threading.Lock()

    def serve(judge, user):
        if judge == "llama":
            assert others_done.wait(10), "Claude and Gemini waited for Llama"
            return None
        with lock:
            served.append(judge)
            if len(served) == 2 * N_JOBS:
                others_done.set()
        return None

    fake_judges(monkeypatch, serve)
    judge.main()
    assert all(len(judge.done_jobs(judge.read_answers(j))) == N_JOBS for j in config.JUDGES)


def test_every_call_gets_the_stop_so_a_stop_cuts_its_retries_short(panel_env, monkeypatch):
    panel_env.append(make_pairs())
    fake_judges(monkeypatch)
    stops = []
    monkeypatch.setattr(openrouter, "attempts", lambda http, pin, user, stopped=None: stops.append(stopped) or iter(()))
    judge.main()
    assert len(stops) == N_JOBS * 3 and all(isinstance(s, threading.Event) for s in stops)


def test_a_rejected_job_is_done(panel_env, monkeypatch):
    panel_env.append(make_pairs())
    fake_judges(monkeypatch, lambda judge, user: httpx.Response(400, text="too long") if judge == "llama" else None)
    judge.main()
    assert {x["status"] for x in lines("llama")} == {"rejected"} and lines("llama")[0]["error"].startswith("HTTP 400")
    posts = fake_judges(monkeypatch)
    judge.main()
    assert posts == []


def test_an_unpinned_model_stops_the_run_and_a_rerun_continues(panel_env, monkeypatch):
    panel_env.append(make_pairs())
    other = httpx.Response(200, json={"model": "other/model", "provider": "Google", "choices": []})
    first = fake_judges(monkeypatch, lambda judge, user: other if judge == "gemini" else None)
    with pytest.raises(SystemExit, match="stopped: google/gemini-3.1-flash-lite replied HTTP 200"):
        judge.main()
    assert lines("gemini") == [] and len(first) < N_JOBS * 3
    second = fake_judges(monkeypatch)
    judge.main()
    for name in config.JUDGES:
        assert len(judge.done_jobs(judge.read_answers(name))) == N_JOBS == len(lines(name))
    assert len({json.dumps(p) for p in first + second}) == N_JOBS * 3


def test_a_line_torn_by_a_crash_is_skipped_and_the_next_answer_starts_a_line_of_its_own(panel_env, monkeypatch):
    whole = json.dumps(
        dict.fromkeys(judge.FIELDS) | {"item_key": "p1", "order": "o1", "prompt": "main", "status": "ok"}
    )
    config.NEW_ANSWERS.mkdir()
    log = config.NEW_ANSWERS / "claude.jsonl"
    log.write_text(whole + "\n" + whole[:20], encoding="utf-8")
    assert len(judge.read_answers("claude")) == 1
    panel_env.append(make_pairs())
    fake_judges(monkeypatch)
    judge.main()
    assert log.read_text(encoding="utf-8").splitlines()[1] == whole[:20]
    assert len(judge.read_answers("claude")) == 1 + N_JOBS


def test_ctrl_c_during_a_call_stops_every_judge(panel_env, monkeypatch):
    panel_env.append(make_pairs())
    count = {"calls": 0}

    def serve(name, user):
        count["calls"] += 1
        if count["calls"] == 3:
            raise KeyboardInterrupt
        return None

    posts = fake_judges(monkeypatch, serve)
    with pytest.raises(KeyboardInterrupt):
        judge.main()
    assert len(posts) < 3 + 3 * config.WORKERS < N_JOBS * 3  # only calls already in flight finish
