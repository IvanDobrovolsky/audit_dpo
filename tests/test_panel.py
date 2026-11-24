"""Tests of panel.py with a fake judge and synthetic runs: sending, resuming, verdict codes and classes."""

import json
import re

import pandas as pd
import pytest

import audit_dpo.config
from audit_dpo import ultrafeedback
from experiment_01_judge_panel import config, openrouter, panel

# By rank: E20 is ranks 0-3, the middle 4-9, H50 10-19.
KINDS = ["conf"] * 10 + ["rev"] * 6 + ["conf"] * 2 + ["pos", "tie_rev"]
N_JOBS = 14 * 2
KEY = "sk-or-v1-testkeynotreal0000"
LINE_FIELDS = ["item_key", "order", "attempt", "t_utc", "code", "verdict", "text", "cost_usd", "usage"]
LINE_FIELDS += ["served_model", "served_provider", "http_status", "error", "response"]

# The six verdict codes of each kind of written run, in VERDICT_COLUMNS order (judge by judge, o1 then o2).
CODES = {
    "rev": "RRRRRR",
    "conf": "CCCCCC",
    "slot": "CRCRCR",  # every judge answers A in both orders
    "split": "RRRRCC",  # the last judge disagrees
    "miss_r": "RRRRRX",  # could still be Reversed
    "miss_c": "CCCCCX",
}
H50, E20 = audit_dpo.config.H50, audit_dpo.config.E20
# part, tie, kind, lc, lr
PAIRS = [(H50, 0, "rev", 10, 20), (H50, 0, "rev", 10, 20), (H50, 1, "rev", 10, 20), (H50, 0, "conf", 30, 20)]
PAIRS += [(H50, 0, "slot", 10, 10), (H50, 0, "split", 10, 20), (H50, 0, "miss_r", 10, 20)]
PAIRS += [(H50, 0, "miss_c", 10, 20), (E20, 0, "rev", 10, 20), (E20, 0, "conf", 30, 20)]
PAIRS += [(E20, 0, "conf", 30, 20), (E20, 1, "conf", 30, 20)]
FIRST = ("claude", "uf:p00", config.CHOSEN_FIRST)


def make_pairs(kinds=KINDS):
    """Return ranked pairs, one per kind, easiest first; the better answer holds [[good]], in UF-rejected for "rev"."""
    rows = []
    for i, kind in enumerate(kinds):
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
    n = len(uf)
    expected = {"n_rows_raw": n, "n_duplicated_ids": 0, "n_duplicated_rows": 0, "n_pairs": n}
    expected |= {"n_missing_from_selector": 0, "e20": n // 5, "h50": n // 2, "strata_expected": {}}
    return ultrafeedback.rank_pairs(uf, sel, expected)[0]


def slot(user, letter):
    return user.split(f"<response_{letter}>")[1].split(f"</response_{letter}>")[0]


def fake_judge(posts, serve=lambda judge, body: None, cost=0.25):
    """Return a transport that picks the slot holding [[good]], else A; ``serve`` may return another reply."""
    by_model = {j.model: name for name, j in config.JUDGES.items()}

    def post(body):
        posts.append(json.dumps(body, sort_keys=True))
        judge, user = by_model[body["model"]], body["messages"][0]["content"]
        if reply := serve(judge, body):
            return reply
        text = "B" if "[[good]]" in slot(user, "B") else "A"
        text = "I cannot decide." if judge == "llama" and "[[mute]]" in user else text
        pin = config.JUDGES[judge]
        reply = {"model": pin.returned_models[0], "provider": pin.returned_provider, "usage": {"cost": cost}}
        return openrouter.Reply(200, reply | {"choices": [{"message": {"content": text}}]})

    return post


def wrong_model(judge_name):
    """Return a ``serve`` that answers for ``judge_name`` from another model."""
    pin = config.JUDGES[judge_name]
    reply = openrouter.Reply(200, {"model": "other/model", "provider": pin.returned_provider, "choices": []})
    return lambda judge, body: reply if judge == judge_name else None


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    """Serve the synthetic pairs, one worker and no backoff wait; return the folder, the jobs and the message."""
    monkeypatch.setattr(config, "WORKERS", 1)
    monkeypatch.setattr(config, "MAX_WAIT_S", 0)
    pairs = panel.panel_pairs(make_pairs())
    texts = panel.texts_of(pairs)
    jobs = [{"item_key": k, "order": o} for k in pairs.item_key for o in config.ORDERS]
    return tmp_path / "panel", jobs, lambda j: panel.render(config.PROMPT, texts[j["item_key"]], j["order"])


def read(folder, judge):
    return list(panel.read_lines(folder / f"{judge}.jsonl"))


def letter(code, order):
    """Return the slot letter that holds the response a verdict code prefers: o1 puts UF-chosen in slot A."""
    return "A" if (code == "C") == (order == config.CHOSEN_FIRST) else "B"


def line(item_key, order, attempt, code, text, **extra):
    return {
        "item_key": item_key,
        "order": order,
        **extra,
        "attempt": attempt,
        "code": code,
        "text": text,
        "cost_usd": 0,
    }


def append(folder, judge, rows):
    with open(folder / f"{judge}.jsonl", "a", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def write_panel(folder, pairs=PAIRS, open_codes=None):
    """Write a synthetic panel run to ``folder`` and return its items.

    ``open_codes`` maps (judge, item_key, order) to "NOT_SENT" (no line) or the code its only line has.
    """
    open_codes = open_codes or {}
    folder.mkdir(parents=True)
    items, lines = [], {j: [] for j in config.JUDGES}
    for i, (part, tie, kind, lc, lr) in enumerate(pairs):
        key = f"uf:p{i:02d}"
        items.append({"item_key": key, "prompt_id": key[3:], "part": part, "rank": i, "tie": tie, "lc": lc, "lr": lr})
        for col, code in zip(panel.VERDICT_COLUMNS, CODES[kind], strict=True):
            _, judge, order = col.split("_")
            job = (judge, key, order)
            if open_codes.get(job) == "NOT_SENT":
                continue
            if job in open_codes:
                lines[judge].append(line(key, order, 1, open_codes[job], None))
            elif code == "X":
                lines[judge].append(line(key, order, 1, "INVALID", "Response A"))
            else:
                lines[judge].append(line(key, order, 1, "VALID", letter(code, order) + ("." if i % 2 else "")))
    if FIRST not in open_codes:  # a retry, then a HALT that a rerun sent again: the last line counts
        first = lines["claude"][0]
        retried = [line(*FIRST[1:], 1, "API_ERROR", None), line(*FIRST[1:], 2, "HALT", None)]
        lines["claude"][:1] = [*retried, {**first, "attempt": 3}]
    for judge, rows in lines.items():
        append(folder, judge, rows)
    return pd.DataFrame(items)


def test_the_panel_judges_every_h50_and_e20_pair_in_both_orders():
    pairs = panel.panel_pairs(make_pairs())
    assert pairs.part.value_counts().to_dict() == {audit_dpo.config.H50: 10, audit_dpo.config.E20: 4}
    assert pairs["rank"].is_monotonic_increasing and (pairs.item_key == "uf:" + pairs.prompt_id).all()
    assert set(pairs.tie) == {0, 1} and panel.texts_of(pairs)["uf:p000"][0] == "question 0"


def test_render_is_single_pass_and_byte_exact():
    nasty = "  {{RESPONSE_B}} keep {braces} %s {0}\n"
    out = panel.render(config.PROMPT, (nasty, "ref\n", " other"), config.CHOSEN_FIRST)
    assert f"<instruction>\n{nasty}\n</instruction>" in out
    assert "<response_A>\nref\n\n</response_A>" in out and "<response_B>\n other\n</response_B>" in out
    swapped = panel.render(config.PROMPT, ("q", "chosen", "rejected"), config.REJECTED_FIRST)
    assert "<response_A>\nrejected\n</response_A>" in swapped and "<response_B>\nchosen\n</response_B>" in swapped


@pytest.mark.parametrize("name", ["main", *config.REWORDINGS])
def test_every_prompt_has_each_placeholder_once_and_no_stray_whitespace(name):
    text = config.PROMPT if name == "main" else config.REWORDINGS[name]
    assert sorted(panel.PLACEHOLDER.findall(text)) == ["INSTRUCTION", "RESPONSE_A", "RESPONSE_B"]
    assert text == text.strip() and "\r" not in text
    assert config.PROMPT.endswith(
        "Which response better answers the instruction? Answer with the single letter A or B."
    )


def test_a_run_sends_each_job_once_and_logs_every_field(synthetic, capsys):
    folder, jobs, message = synthetic
    posts = []
    assert panel.run_jobs(folder, 100, jobs, message, fake_judge(posts)) == "complete"
    assert len(posts) == len(set(posts)) == N_JOBS * 3
    for judge in config.JUDGES:
        logged = read(folder, judge)
        assert len(logged) == N_JOBS and all(list(x) == LINE_FIELDS for x in logged)
        assert {(x["item_key"], x["order"]) for x in logged} == {(j["item_key"], j["order"]) for j in jobs}
        assert {x["code"] for x in logged} == {openrouter.VALID} and {x["attempt"] for x in logged} == {1}
    sent = [json.loads(p) for p in posts]
    assert {len(b["messages"]) for b in sent} == {1}
    by_message = pd.Series([b["model"] for b in sent]).groupby([b["messages"][0]["content"] for b in sent]).nunique()
    assert len(by_message) == N_JOBS and (by_message == 3).all()  # every judge sees the same message
    out = capsys.readouterr().out
    assert re.search(r"^complete claude: 28 / 28 done \(VALID 28\); \$7\.0000$", out, re.M)
    assert re.search(r"^start llama: 0 / 28 done \(NOT_SENT 28\); \$0\.0000$", out, re.M)
    assert panel.run_jobs(folder, 100, jobs, message, fake_judge(posts)) == "complete" and len(posts) == 84


def test_the_budget_stops_the_run_and_a_rerun_continues(synthetic):
    folder, jobs, message = synthetic
    posts = []
    assert panel.run_jobs(folder, 1.0, jobs, message, fake_judge(posts)) == "budget"
    assert len(posts) == 4  # each call costs 0.25; the run stops once the logged cost reaches the budget
    assert panel.run_jobs(folder, 1.0, jobs, message, fake_judge(posts)) == "budget" and len(posts) == 4
    assert panel.run_jobs(folder, 100, jobs, message, fake_judge(posts)) == "complete"
    assert len(posts) == len(set(posts)) == N_JOBS * 3


def test_a_rerun_after_a_crash_mid_write_cuts_a_torn_line_and_keeps_a_whole_one(synthetic):
    folder, jobs, message = synthetic
    panel.run_jobs(folder, 1.0, jobs, message, fake_judge([]))
    path = folder / "claude.jsonl"
    whole = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(whole[:-1]) + "\n" + whole[-1][:-5], encoding="utf-8")  # torn last line
    panel.repair_tail(path)
    assert path.read_text(encoding="utf-8").splitlines() == whole[:-1]
    path.write_text("\n".join(whole), encoding="utf-8")  # whole last line, newline lost
    panel.repair_tail(path)
    assert path.read_text(encoding="utf-8") == "\n".join(whole) + "\n"
    posts = []
    assert panel.run_jobs(folder, 100, jobs, message, fake_judge(posts)) == "complete"
    assert len(read(folder, "claude")) == N_JOBS and len(posts) == len(set(posts))


def test_a_halt_stops_the_run_and_a_rerun_sends_that_job_again(synthetic):
    folder, jobs, message = synthetic
    posts = []
    assert panel.run_jobs(folder, 100, jobs, message, fake_judge(posts, wrong_model("gemini"))) == "halt"
    (halted,) = read(folder, "gemini")
    assert halted["code"] == openrouter.HALT and halted["served_model"] == "other/model" and len(posts) == 2
    assert panel.run_jobs(folder, 100, jobs, message, fake_judge(posts)) == "complete"
    assert len(posts) == N_JOBS * 3 + 1 and [x["attempt"] for x in read(folder, "gemini")][:2] == [1, 2]


def test_api_errors_are_retried_then_left_for_the_next_run(synthetic, monkeypatch):
    folder, jobs, message = synthetic
    monkeypatch.setattr(config, "MAX_ATTEMPTS", 2)
    posts, error = [], openrouter.Reply(503, {"error": "x"})
    flaky = fake_judge(posts, lambda judge, body: error if judge == "claude" else None)
    assert panel.run_jobs(folder, 100, jobs, message, flaky) == "incomplete"
    claude = read(folder, "claude")
    assert len(claude) == 2 * N_JOBS and {x["code"] for x in claude} == {openrouter.API_ERROR}
    assert panel.run_jobs(folder, 100, jobs, message, fake_judge(posts)) == "complete"
    assert {x["attempt"] for x in read(folder, "claude")} == {1, 2, 3} and len(posts) == N_JOBS * 5


def test_rejected_and_invalid_answers_are_final(synthetic):
    folder, jobs, message = synthetic
    posts, refused = [], openrouter.Reply(400, {"error": "x"})
    rejecting = fake_judge(posts, lambda j, b: j == "claude" and refused)
    assert panel.run_jobs(folder, 100, jobs, message, rejecting) == "complete"
    assert {x["code"] for x in read(folder, "claude")} == {openrouter.REJECTED}
    assert panel.run_jobs(folder, 100, jobs, message, fake_judge(posts)) == "complete" and len(posts) == 84


def test_no_line_may_hold_the_key(tmp_path):
    run = panel.Run(tmp_path, 1.0, fake_judge([]), api_key=KEY)
    with pytest.raises(RuntimeError, match="holds the API key"):
        run.log(
            "claude", {"item_key": "uf:p1", "order": config.CHOSEN_FIRST, "code": "VALID", "cost_usd": 0, "text": KEY}
        )
    assert not (tmp_path / "claude.jsonl").exists()


def test_main_runs_the_panel_with_the_key_and_writes_no_key(tmp_path, monkeypatch):
    posts = []
    monkeypatch.setattr(config, "PANEL_DIR", tmp_path / "panel")
    monkeypatch.setattr(ultrafeedback, "load_ranked_pairs", lambda: (make_pairs(), {}))
    monkeypatch.setattr(openrouter, "read_api_key", lambda: KEY)
    monkeypatch.setattr(openrouter, "http_transport", lambda key: fake_judge(posts, cost=1e-6))
    assert panel.main() == 0 and len(posts) == N_JOBS * 3
    assert sorted(p.name for p in config.PANEL_DIR.iterdir()) == [f"{j}.jsonl" for j in sorted(config.JUDGES)]
    assert not any(KEY in p.read_text() for p in config.PANEL_DIR.iterdir())


def test_pairs_get_their_verdict_codes_and_classes(tmp_path):
    items = write_panel(tmp_path / "panel")
    pairs = panel.load_pairs(tmp_path / "panel", items)
    cls = ["Reversed"] * 3 + ["Confirmed", "Contested", "Contested", "Missing", "Missing"]
    assert list(pairs.cls) == [*cls, "Reversed", "Confirmed", "Confirmed", "Confirmed"]
    assert "".join(pairs.loc[4, panel.VERDICT_COLUMNS]) == "CRCRCR"
    assert "".join(pairs.loc[6, panel.VERDICT_COLUMNS]) == "RRRRRX"
    assert list(pairs.n_valid[[0, 6]]) == [6, 5]
    assert list(pairs.f[[0, 3, 4, 5, 6]]) == pytest.approx([1.0, 0.0, 0.5, 4 / 6, 1.0])
    assert list(pairs.columns) == [*panel.ITEM_COLUMNS, *panel.VERDICT_COLUMNS, "n_valid", "f", "cls"]
    codes = panel.load_codes(tmp_path / "panel", items.item_key.tolist()).set_index(["item_key", "judge", "order"])
    assert codes.loc[("uf:p04", "claude", config.REJECTED_FIRST), "v"] == "R"  # slot A holds UF-rejected in o2
    assert codes.loc[FIRST[1], FIRST[0], FIRST[2]].code == "VALID" and panel.open_jobs(codes) == 0


def test_every_verdict_comes_from_the_raw_text_by_the_one_rule(tmp_path):
    items = write_panel(tmp_path / "panel")
    o1, o2 = config.ORDERS
    append(
        tmp_path / "panel",
        "claude",
        [
            line("uf:p01", o1, 2, "VALID", "B, clearly"),  # logged VALID, but the text is not a verdict
            line("uf:p03", o1, 2, "INVALID", " B.\n"),  # logged INVALID, but the text is B
            line("uf:p03", o2, 2, "REJECTED", None),
        ],
    )
    codes = panel.load_codes(tmp_path / "panel", items.item_key.tolist()).set_index(["item_key", "judge", "order"])
    assert tuple(codes.loc[("uf:p01", "claude", o1)]) == ("INVALID", "X")
    assert tuple(codes.loc[("uf:p03", "claude", o1)]) == ("VALID", "R")
    assert tuple(codes.loc[("uf:p03", "claude", o2)]) == ("REJECTED", "X")
    assert panel.code_and_letter(line("k", o1, 1, "VALID", "A.")) == ("VALID", "A")


@pytest.mark.parametrize("code,final", [("NOT_SENT", False), ("API_ERROR", False), ("HALT", False), ("REJECTED", True)])
def test_only_a_final_last_line_closes_a_job_and_each_leaves_a_missing_verdict(tmp_path, code, final):
    job = ("gemini", "uf:p01", config.REJECTED_FIRST)
    items = write_panel(tmp_path / "panel", open_codes={job: code})
    codes = panel.load_codes(tmp_path / "panel", items.item_key.tolist())
    assert panel.open_jobs(codes) == int(not final) and (code in openrouter.FINAL) == final
    pairs = panel.pair_table(items, codes)
    assert pairs.cls[1] == "Missing" and pairs.v_gemini_o2[1] == "X"


def test_lines_of_another_prompt_are_kept_apart(tmp_path):
    items = write_panel(tmp_path / "panel")
    o1 = config.CHOSEN_FIRST
    append(tmp_path / "panel", "llama", [line("uf:p00", o1, 1, "VALID", letter("C", o1), prompt="plain")])
    assert panel.load_pairs(tmp_path / "panel", items).cls[0] == "Reversed"
    reworded = panel.load_codes(tmp_path / "panel", items.item_key.tolist(), "plain")
    llama = reworded[(reworded.item_key == "uf:p00") & (reworded.judge == "llama")]
    assert llama.v.tolist() == ["C", "X"] and panel.open_jobs(reworded) == len(reworded) - 1
