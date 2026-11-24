"""Tests of the judge-panel CLI on the synthetic frame, with a fake judge."""

import csv
import datetime as dt
import importlib.util
import io
import json
from types import SimpleNamespace

import pytest
from conftest import fake_answer, make_fake_post

from audit_dpo import constants, pipeline
from panel import audit, build, load_config, openrouter, prompts, score

_spec = importlib.util.spec_from_file_location(
    "judge_panel", constants.repo_path("experiment_01_judge_panel/judge_panel.py")
)
jp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jp)

PINS = openrouter.load_pins()
NOW = dt.datetime.now(dt.UTC)
AUTHORS = ("ivan", "keshav", "wen")


def csv_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def small_config(monkeypatch):
    """Shrink the wording and audit sizes to fit the 60-pair synthetic frame."""
    cfg = load_config()["judge_panel"]
    monkeypatch.setitem(cfg["wording_check"], "n", {"Reversed": 5, "Confirmed": 3, "Contested": 2})
    for k, v in {
        "n_pairs": 18,
        "n_random_h50": 8,
        "n_reversed": 8,
        "n_confirmed_h50": 1,
        "bootstrap_replicates": 50,
    }.items():
        monkeypatch.setitem(cfg["audit"], k, v)


@pytest.fixture
def rewordings(tmp_path, monkeypatch):
    """Pin two fixture rewordings of the census prompt in a temporary prompt folder."""
    cfg = load_config()["panel_prompts"]
    main = prompts.load_panel_prompts()["pairwise_main"]
    folder = tmp_path / "prompts"
    folder.mkdir()
    (folder / main.path.name).write_bytes(main.path.read_bytes())
    specs = dict(cfg["prompts"])
    for i in (1, 2):
        text = main.text.replace(
            "Which response better answers", f"Fixture rewording {i}: which response better answers"
        )
        (folder / f"reword_{i}.txt").write_bytes(text.encode("utf-8"))
        specs[f"reword_{i}"] = {
            "file": f"reword_{i}.txt",
            "kind": "pairwise",
            "role": "fixture",
            "sha256": build.sha256_text(text),
        }
    monkeypatch.setitem(cfg, "dir", str(folder))
    monkeypatch.setitem(cfg, "prompts", specs)


def run_census(tmp_path, fr, annotations, post=None):
    census = tmp_path / "runs" / "census-t"
    jp.build_census(census, "census-t", fr, {}, annotations)
    texts = build.texts_for(fr, score.load_items(census).item_key)
    summary = jp.execute_run(census, 1.0, post or make_fake_post(PINS), (), texts, workers=2, sleep=lambda s: None)
    return census, texts, summary


def test_census_build_counts_and_estimate(tmp_path, synthetic, annotations):
    fr, _ = synthetic
    m = jp.build_census(tmp_path / "c", "c", fr, {}, annotations)
    assert m["counts"]["items_by_part"] == {"E20": 12, "H50": 30}
    assert m["counts"]["requests"] == 42 * 3 * 2
    assert m["counts"]["ties_by_part"] == {"H50": 2}
    assert "code_uncommitted" in m["git"]
    e = m["estimate_usd"]
    assert set(e["per_judge"]) == {"claude", "gemini", "llama33"}
    assert 0 < e["total_point_usd"] < e["total_worst_usd"]
    rows = openrouter.read_jsonl(tmp_path / "c" / "requests.jsonl")
    assert {r["prompt_id"] for r in rows} == {"pairwise_main"} and {r["replicate"] for r in rows} == {1}
    template = json.loads((tmp_path / "c" / "approval_template.json").read_text())
    assert template["requests_sha256"] == m["outputs_sha256"]["requests.jsonl"] and template["cap_usd"] is None
    items = score.load_items(tmp_path / "c")
    assert set(build.ANNOTATION_COLUMNS) <= set(items.columns)
    jp.print_build(m, tmp_path / "c")


def test_census_run_score_and_flips(tmp_path, synthetic, annotations):
    fr, plan = synthetic
    census, _, summary = run_census(tmp_path, fr, annotations)
    assert summary["sent"] == 252 and not summary["halted"]
    s = jp.score_census_run(census)
    assert s["complete"] is True
    h50 = s["q1"]["parts"]["H50"]
    assert {k: h50["all"][k]["k"] for k in score.CLASSES} == {
        "Reversed": 22,
        "Confirmed": 4,
        "Contested": 3,
        "Missing": 1,
    }
    assert h50["ties"]["Reversed"]["k"] == 2 and h50["nontie"]["Reversed"]["k"] == 20
    e20 = s["q1"]["parts"]["E20"]["all"]
    assert {k: e20[k]["k"] for k in score.CLASSES} == {
        "Reversed": 2,
        "Confirmed": 8,
        "Contested": 2,
        "Missing": 0,
    }
    # flip_ties is on, so the two Reversed H50 ties are flipped and also listed in reversed_ties.csv
    flips = csv_rows(census / "score" / "flips.csv")
    want = sorted(p for p, kind in plan.items() if kind in ("rev", "tie_rev") and int(p[1:]) >= 30)
    assert [r["prompt_id"] for r in flips] == want and s["flips_that_are_ties"] == 2
    assert len(csv_rows(census / "score" / "reversed_ties.csv")) == 2
    assert s["invalid_counts"]["llama33"]["H50"] == {"INVALID": 2, "VALID_STRICT": 58}  # one muted pair, two orders
    claude = s["judge_agreement"]["all"]["per_judge"]["claude"]
    assert claude["order_consistency"]["k"] == 42 - 5  # the five [[even]] pairs follow slot A
    splits = csv_rows(census / "score" / "splits.csv")
    assert {r["split"] for r in splits} == set(score.SPLITS)
    assert jp.check_score(census) == []
    jp.print_census_score(s, census)
    (census / "score" / "splits.csv").write_text("changed\n")
    assert jp.check_score(census) == ["splits.csv: differs"]


def test_incomplete_census_never_writes_the_final_flip_list(tmp_path, synthetic, annotations):
    fr, _ = synthetic
    fake = make_fake_post(PINS)

    def flaky(body):  # every request for one H50 pair fails with HTTP 500
        if "\nquestion 33\n" in body["messages"][0]["content"]:
            return 500, {}, {"error": "x"}, None
        return fake(body)

    census, _, _ = run_census(tmp_path, fr, annotations, post=flaky)
    _, info = score.load_verdicts(census)
    assert info["open_by_code"] == {"API_ERROR": 6}
    assert len(openrouter.done_keys(census / "raw.jsonl")) == 252 - 6  # `run` would send these 6 again
    s = jp.score_census_run(census)
    assert s["complete"] is False
    assert not (census / "score" / "flips.csv").exists() and (census / "score" / "flips_INCOMPLETE.csv").exists()
    with pytest.raises(SystemExit, match="not complete"):
        jp.census_state(census)
    jp.print_census_score(s, census)
    pairs, *_ = jp.census_state(census, accept_api_errors=True)
    assert (pairs.status == "Missing").sum() == 2  # the muted pair and the failed pair
    halted = {"open_by_code": {"API_ERROR": 2, "HALT": 1, "NOT_SENT": 3}}
    assert score.blocking_open(halted, True) == 4 and score.blocking_open(halted, False) == 6
    assert jp.score_census_run(census, accept_api_errors=True)["complete"] is True
    # requests never sent block the census even when API errors are accepted
    raw = census / "raw.jsonl"
    lines = raw.read_text().splitlines()
    raw.write_text("\n".join(lines[: len(lines) // 2]) + "\n")
    with pytest.raises(SystemExit, match="not complete"):
        jp.census_state(census, accept_api_errors=True)


def test_flip_ties_off_keeps_tie_labels(tmp_path, synthetic, annotations, monkeypatch):
    monkeypatch.setitem(load_config()["judge_panel"], "flip_ties", False)
    fr, _ = synthetic
    census, _, _ = run_census(tmp_path, fr, annotations)
    s = jp.score_census_run(census)
    assert s["flips"] == 20 and s["flips_that_are_ties"] == 0 and s["reversed_ties_h50"] == 2


def test_resume_sends_nothing_twice(tmp_path, synthetic, annotations):
    fr, _ = synthetic
    census, texts, _ = run_census(tmp_path, fr, annotations)
    again = jp.execute_run(census, 1.0, lambda body: pytest.fail("must not send"), (), texts, workers=2)
    assert again["sent"] == 0 and again["skipped_done"] == 252
    assert len(openrouter.read_jsonl(census / "sessions.jsonl")) == 2


def test_a_second_run_cannot_start_while_one_is_active(tmp_path, synthetic, annotations):
    fr, _ = synthetic
    census = tmp_path / "runs" / "census-t"
    jp.build_census(census, "census-t", fr, {}, annotations)
    texts = build.texts_for(fr, score.load_items(census).item_key)
    fake = make_fake_post(PINS)
    nested = {}

    def post(body):
        if not nested:
            with pytest.raises(SystemExit, match="another paid run"):
                jp.execute_run(census, 1.0, fake, (), texts, workers=1)
            nested["refused"] = True
        return fake(body)

    jp.execute_run(census, 1.0, post, (), texts, workers=1, sleep=lambda s: None)
    assert nested == {"refused": True}


def test_run_stops_at_a_kill_file_and_at_the_approval_expiry(tmp_path, synthetic, annotations, monkeypatch):
    fr, _ = synthetic
    census = tmp_path / "runs" / "census-t"
    jp.build_census(census, "census-t", fr, {}, annotations)
    texts = build.texts_for(fr, score.load_items(census).item_key)
    monkeypatch.setattr(jp, "RUNS", census.parent)
    for kill in (census.parent / "KILL", census / "KILL"):
        kill.touch()
        s = jp.execute_run(census, 1.0, make_fake_post(PINS), (), texts, workers=1)
        assert s["sent"] == 0 and s["halted"] == "kill file present"
        kill.unlink()
    past = dt.datetime.now(dt.UTC) - dt.timedelta(seconds=1)
    s = jp.execute_run(census, 1.0, make_fake_post(PINS), (), texts, workers=1, deadline_utc=past)
    assert s["sent"] == 0 and s["halted"] == "approval expired"


def test_wording_build_refuses_without_rewordings(tmp_path, monkeypatch):
    monkeypatch.setattr(jp, "RUNS", tmp_path)
    monkeypatch.setattr(jp.pipeline, "load_frame", lambda: pytest.fail("must refuse before loading the frame"))
    match = "no rewordings yet: pin reword_1, reword_2 in panel_prompts"
    with pytest.raises(SystemExit, match=match):
        jp.main(["build", "--set", "wording", "--run-id", "w", "--source-run-id", "c", "--unblind"])
    with pytest.raises(SystemExit, match=match):
        jp.build_wording(tmp_path / "w", "w", tmp_path / "c", None, {}, NOW)


def test_wording_check_end_to_end(tmp_path, synthetic, annotations, small_config, rewordings, monkeypatch):
    fr, _ = synthetic
    monkeypatch.setattr(jp.pipeline, "git_state", lambda *a, **k: clean())
    census, _, _ = run_census(tmp_path, fr, annotations)
    last = dt.datetime.fromisoformat(score.load_verdicts(census)[1]["last_call_utc"])
    wording = tmp_path / "runs" / "wording-t"
    with pytest.raises(SystemExit, match="24 h"):
        jp.build_wording(wording, "wording-t", census, fr, {}, last + dt.timedelta(hours=23.9))
    m = jp.build_wording(wording, "wording-t", census, fr, {}, last + dt.timedelta(hours=24))
    with pytest.raises(SystemExit, match="24 h"):
        jp.check_run(wording, 1.0, approval(tmp_path, m), NOW, git=clean())
    assert {k: v["drawn"] for k, v in m["draw"].items()} == {"Reversed": 5, "Confirmed": 3, "Contested": 2}
    assert m["source_raw_sha256"] == jp.raw_sha256(census) and m["census_flip_ties"] is True
    assert m["counts"]["requests"] == 10 * 3 * 3 * 2
    rows = openrouter.read_jsonl(wording / "requests.jsonl")
    assert {(r["prompt_id"], r["replicate"]) for r in rows} == {("reword_1", 1), ("reword_2", 1), ("pairwise_main", 2)}
    texts = build.texts_for(fr, score.load_items(wording).item_key)
    jp.execute_run(wording, 1.0, make_fake_post(PINS), (), texts, workers=2, sleep=lambda s: None)
    s = jp.score_wording_run(wording)
    # the fake judge ignores wording, so every class is kept under every run
    for cls in ("Reversed", "Confirmed", "Contested"):
        for run in ("rerun", "reword_1", "reword_2"):
            assert s["classes"][cls]["runs"][run]["keeps_class"]["p"] == 1.0
        assert s["classes"][cls]["vs_rerun"]["reword_1"]["diff"] == 0.0
    assert s["classes"]["all"]["agreement"]["census~rerun"]["krippendorff_alpha"]["value"] == pytest.approx(1.0)
    assert jp.check_score(wording) == []
    jp.print_wording_score(s, wording)
    jp.print_build(m, wording)
    # a census raw log that changes after the draw makes the wording check stale
    with open(census / "raw.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="raw log changed"):
        jp.check_run(wording, 1.0, approval(tmp_path, m), NOW, git=clean())
    with pytest.raises(SystemExit, match="raw log changed"):
        jp.score_wording_run(wording)


def write_labels(tmp_path, audit_dir, pick):
    """Fill every author's sheet with ``pick(author, row) -> label`` and return the labels folder."""
    labels = tmp_path / "labels"
    labels.mkdir(exist_ok=True)
    for a in AUTHORS:
        rs = csv_rows(audit_dir / "sheets" / audit.sheet_name(a))
        with open(labels / audit.sheet_name(a), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            for r in rs:
                w.writerow({**r, "label": pick(a, r)})
    return labels


def test_audit_sheets_are_blind_and_score(tmp_path, synthetic, annotations, small_config):
    fr, _ = synthetic
    census, _, _ = run_census(tmp_path, fr, annotations)
    audit_dir = tmp_path / "runs" / "audit-t"
    m = jp.make_audit(census, audit_dir, "audit-t", fr)
    assert m["n_pairs"] == 18
    key = csv_rows(audit_dir / "key" / "audit_key.csv")
    parts = [r["part"] for r in key]
    assert [parts.count(p) for p in audit.PARTS] == [8, 8, 1, 1]
    assert len({r["item_key"] for r in key}) == 18
    n_flip = sum(r["flip"] == "True" for r in key)
    assert n_flip >= 8
    assert len((audit_dir / "key" / "salt.txt").read_text().strip()) == 32
    header, question = prompts.question_parts(prompts.load_panel_prompts()["pairwise_main"].text)
    assert (
        header == ""
        and question == "Which response better answers the instruction? Answer with the single letter A or B."
    )
    instructions = (audit_dir / "INSTRUCTIONS.txt").read_text()
    shown = (
        "<instruction>\n[instruction]\n</instruction>\n\n<response_A>\n[response A]\n</response_A>\n\n"
        f"<response_B>\n[response B]\n</response_B>\n\n{question}"
    )
    assert f"\n---\n{shown}\n---\n" in instructions and "system" not in instructions
    sheets = {a: (audit_dir / "sheets" / audit.sheet_name(a)).read_text() for a in AUTHORS}
    for text in sheets.values():
        for word in ("Reversed", "Confirmed", "Contested", "random_h50", "anchor", "panel", "p0", "p01", "uf:"):
            assert word not in text
        table = list(csv.reader(io.StringIO(text)))
        assert table[0] == audit.SHEET_COLUMNS and {len(r) for r in table} == {len(audit.SHEET_COLUMNS)}
    rows = {a: csv_rows(audit_dir / "sheets" / audit.sheet_name(a)) for a in sheets}
    assert all(r["question"] == question and r["label"] == "" for rs in rows.values() for r in rs)
    ids = [r["id"] for r in rows["ivan"]]
    assert ids == sorted(ids) == [r["id"] for r in rows["wen"]]  # row order says nothing about the part
    assert any(x["response_A"] != y["response_A"] for x, y in zip(rows["ivan"], rows["wen"], strict=True))
    with pytest.raises(SystemExit, match="exists"):
        jp.make_audit(census, audit_dir, "audit-t", fr)

    # The authors label like the fake judge, except that wen always answers B.
    def pick(a, r):
        user = f"<response_A>{r['response_A']}</response_A><response_B>{r['response_B']}</response_B>"
        return "B" if a == "wen" else fake_answer(a, user)

    labels = write_labels(tmp_path, audit_dir, pick)
    s = jp.score_audit_run(audit_dir, labels)
    assert s["labels_per_author"] == {"ivan": 18, "keshav": 18, "wen": 18}
    assert s["precision_panel_reversed"]["p"] == 1.0 and s["precision_panel_reversed"]["n"] == n_flip
    assert s["per_part"]["anchor"]["agrees_with_panel"]["p"] == 1.0
    # ivan and keshav agree except on [[even]] pairs (the fake picks slot A), where their own A/B orders differ
    split = sum(r["panel_status"] == "Contested" and r["chosen_slot_ivan"] != r["chosen_slot_keshav"] for r in key)
    assert s["agreement"]["authors"]["pairwise"]["ivan~keshav"]["k"] == 18 - split
    assert s["agreement"]["authors"]["fleiss_kappa"]["n_units"] == 18
    assert set(s["majority_vs_judge"]) == {"claude", "gemini", "llama33"}
    boot = s["agreement"]["authors"]["bootstrap_95"]
    assert jp.score_audit_run(audit_dir, labels)["agreement"]["authors"]["bootstrap_95"] == boot  # seeded
    jp.print_audit_score(s, audit_dir)
    # a census raw log that changes after the draw makes the key's classes stale
    with open(census / "raw.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="raw log changed"):
        jp.score_audit_run(audit_dir, labels)


def approval(tmp_path, m, **over):
    a = {
        "set": m["set"],
        "run_id": m["run_id"],
        "requests_sha256": m["outputs_sha256"]["requests.jsonl"],
        "cap_usd": 2.0,
        "approved_by": "test",
        "expires_utc": (NOW + dt.timedelta(hours=2)).isoformat(),
    } | over
    path = tmp_path / "approval.json"
    path.write_text(json.dumps(a))
    return path


def clean():
    return {"commit": "x", "dirty": False, "code_uncommitted": [], "code_blobs": {}}


@pytest.fixture
def built(tmp_path, synthetic, annotations, monkeypatch):
    """A census built as if from a clean, committed tree."""
    fr, _ = synthetic
    monkeypatch.setattr(jp.pipeline, "git_state", lambda *a, **k: clean())
    run_dir = tmp_path / "c"
    return run_dir, jp.build_census(run_dir, "c", fr, {}, annotations)


def test_run_guards_accept_a_valid_approval(tmp_path, built):
    run_dir, m = built
    manifest, expires = jp.check_run(run_dir, 1.5, approval(tmp_path, m), NOW, git=clean())
    assert manifest["run_id"] == "c" and expires > NOW


@pytest.mark.parametrize(
    "over,cap,git,match",
    [
        pytest.param(None, 1.0, clean(), "not found", id="no-approval"),
        pytest.param({"requests_sha256": "0" * 64}, 1.0, clean(), "requests_sha256", id="other-requests"),
        pytest.param({}, 2.5, clean(), "above the approved cap", id="cap-above-approved"),
        pytest.param(
            {"expires_utc": (NOW - dt.timedelta(minutes=1)).isoformat()}, 1.0, clean(), "expired", id="expired"
        ),
        pytest.param(
            {
                "run_id": "other",
                "cap_usd": -1,
                "approved_by": " ",
                "expires_utc": (NOW + dt.timedelta(hours=25)).isoformat(),
            },
            1.0,
            clean(),
            "set or run_id differs; cap_usd missing or not a finite number above 0; approved_by missing; "
            "approval expired, not UTC, or more than 24 h ahead",
            id="every-problem-listed",
        ),
        pytest.param({}, 1.0, {**clean(), "dirty": True}, "commit first", id="dirty-tree"),
        pytest.param(
            {},
            1.0,
            {**clean(), "code_uncommitted": ["experiment_01_judge_panel/panel/audit.py"]},
            "experiment_01_judge_panel/panel/audit.py",
            id="uncommitted-code",
        ),
        pytest.param(
            {},
            1.0,
            {"commit": None, "dirty": None, "code_uncommitted": None, "code_blobs": {}},
            "commit first",
            id="git-unavailable",
        ),
    ],
)
def test_run_guards_refuse(tmp_path, built, over, cap, git, match):
    run_dir, m = built
    path = tmp_path / "missing.json" if over is None else approval(tmp_path, m, **over)
    with pytest.raises(SystemExit, match=match):
        jp.check_run(run_dir, cap, path, NOW, git=git)


def test_run_refuses_a_changed_build(tmp_path, synthetic, built):
    fr, _ = synthetic
    run_dir, m = built
    texts = build.texts_for(fr, score.load_items(run_dir).item_key)
    key = next(iter(texts))
    changed = {**texts, key: (texts[key][0], texts[key][1] + " changed", texts[key][2])}
    with pytest.raises(ValueError, match="differs"):
        jp.execute_run(run_dir, 1.0, make_fake_post(PINS), (), changed, workers=1)
    for edit, match in [
        ({"constants_sha256": "0" * 64}, "audit_dpo/constants.yaml changed"),
        ({"config_sha256": "0" * 64}, "experiment_01_judge_panel/config.yaml changed"),
        ({"prompts_sha256": {**m["prompts_sha256"], "pairwise_main": "0" * 64}}, "prompt file changed"),
        (
            {"code_sha256": {**m["code_sha256"], "experiment_01_judge_panel/panel/build.py": "0" * 64}},
            "code that builds requests",
        ),
        ({"git": {**m["git"], "dirty": True}}, "uncommitted code"),
        ({"git": {**m["git"], "code_uncommitted": ["experiment_01_judge_panel/judge_panel.py"]}}, "uncommitted code"),
    ]:
        (run_dir / "manifest.json").write_text(json.dumps(m | edit))
        with pytest.raises(SystemExit, match=match):
            jp.check_run(run_dir, 1.0, approval(tmp_path, m), NOW, git=clean())
    with open(run_dir / "requests.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="changed since the build"):
        jp.check_run(run_dir, 1.0, approval(tmp_path, m), NOW, git=clean())


def test_git_state_lists_untracked_and_changed_code_files(monkeypatch):
    # a fake git: audit.py is not in the commit (untracked) and build.py differs from it
    build_py, audit_py = "experiment_01_judge_panel/panel/build.py", "experiment_01_judge_panel/panel/audit.py"
    outputs = {
        "rev-parse": "abc\n",
        "status": "",
        "ls-tree": f"100644 blob 1111\t{build_py}\n100644 blob 2222\taudit_dpo/frame.py\n",
        "diff": f"{build_py}\n",
    }
    monkeypatch.setattr(pipeline, "_git", lambda *args: outputs[args[0]])
    g = pipeline.git_state([build_py, "audit_dpo/frame.py", audit_py])
    assert g["dirty"] is False and g["code_uncommitted"] == [build_py, audit_py]
    assert g["code_blobs"] == {build_py: "1111", "audit_dpo/frame.py": "2222"}


def test_run_command_needs_the_spend_flag_and_passes_the_key_and_expiry(tmp_path, synthetic, built, monkeypatch):
    fr, _ = synthetic
    run_dir, _ = built
    with pytest.raises(RuntimeError):
        openrouter.OpenRouterCaller(spend_ok=False)
    expires = NOW + dt.timedelta(hours=1)
    seen = {}

    class Caller:
        secrets = ("not-a-real-key",)

        def __init__(self, spend_ok, timeout_s):
            self.post = None

    def execute_run(run_dir, cap, post, secrets, texts, **kw):
        seen.update(secrets=secrets, **kw)
        return {"halted": None}

    monkeypatch.setattr(jp, "RUNS", tmp_path)
    monkeypatch.setattr(jp, "check_run", lambda *a: ({}, expires))
    monkeypatch.setattr(jp.pipeline, "load_frame", lambda: (SimpleNamespace(frame=fr), {}))
    monkeypatch.setattr(jp.openrouter, "OpenRouterCaller", Caller)
    monkeypatch.setattr(jp, "execute_run", execute_run)
    argv = ["run", "--run-id", run_dir.name, "--cap", "1", "--approval", "approval.json"]
    with pytest.raises(SystemExit, match="Refusing"):
        jp.main(argv)
    assert jp.main([*argv, jp.SPEND_FLAG]) == 0
    assert seen["secrets"] == ("not-a-real-key",) and seen["deadline_utc"] == expires


def test_run_ids_cannot_leave_the_runs_folder():
    for run_id in ("../docs", ".", "", "/tmp/x", "a/b", "-x"):
        with pytest.raises(SystemExit, match="bad run id"):
            jp.run_path(run_id)


def test_census_results_need_unblind(tmp_path, built, rewordings, monkeypatch):
    run_dir, _ = built
    monkeypatch.setattr(jp, "RUNS", tmp_path)
    with pytest.raises(SystemExit, match="--unblind"):
        jp.main(["score", "--run-id", run_dir.name])
    with pytest.raises(SystemExit, match="--unblind"):
        jp.main(["build", "--set", "wording", "--run-id", "w", "--source-run-id", run_dir.name])


def test_build_refuses_a_run_that_sent_calls(tmp_path, built):
    run_dir, _ = built
    (run_dir / "raw.jsonl").write_text("")
    with pytest.raises(SystemExit, match="never rebuilt"):
        jp.write_build(run_dir, "c", "census", None, {}, [], {}, {})
