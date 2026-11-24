"""Tests of build_requests.py on a 20-pair synthetic frame; no data files and no API call."""

import hashlib
import json

import pandas as pd
import pytest

import build_requests as br
import config
import openrouter
from audit_dpo import frame

# By frame rank: E20 is ranks 0-3, the middle 4-9, H50 10-19.
KINDS = ["conf"] * 4 + ["conf"] * 6 + ["rev"] * 6 + ["conf"] * 2 + ["even", "tie_rev"]
CLEAN_GIT = {"commit": "abc", "dirty": False, "code_uncommitted": [], "code_blobs": {}}


def make_frame():
    """Return a synthetic frame whose better answer holds [[good]]; "rev" pairs have it in UF-rejected."""
    rows = []
    for i, kind in enumerate(KINDS):
        good, bad = f"answer {i} [[good]]", f"answer {i} weak" + "y" * i
        chosen, rejected = (bad, good) if kind in ("rev", "tie_rev") else (good, bad)
        if kind == "even":
            chosen, rejected = f"answer {i} a", f"answer {i} bb"
        tie = kind == "tie_rev"
        rows.append(
            {
                "prompt_id": f"p{i:02d}",
                "instruction": f"question {i}",
                "chosen_text": chosen,
                "rejected_text": rejected,
                "score_chosen": 8.0,
                "score_rejected": 8.0 if tie else 6.0,
            }
        )
    uf = pd.DataFrame(rows).assign(uf_row=range(len(rows)))
    uf["lc"], uf["lr"] = uf.chosen_text.str.len(), uf.rejected_text.str.len()
    uf["identical_text"] = False
    sel = pd.DataFrame({"prompt_id": uf.prompt_id, "learning_order": [f"0.{100 + i}1" for i in range(len(uf))]})
    n = len(uf)
    expected = {"n_rows_raw": n, "n_duplicated_ids": 0, "n_duplicated_rows": 0, "n_frame": n}
    expected |= {"n_missing_from_selector": 0, "e20": n // 5, "h50": n // 2, "strata_expected": {}}
    return frame.build_frame(uf, frame.load_selector_df(sel), expected).frame


def make_items(fr):
    """Return the census items of a synthetic frame, with made-up sources and fine-grained scores."""
    rows = br.census_rows(fr, config.CENSUS_PARTS)
    source = {p: ("flan" if i % 2 else "sharegpt") for i, p in enumerate(rows.prompt_id)}
    fine = {p: ((4.5, 4.0) if i % 3 else (None, 3.25)) for i, p in enumerate(rows.prompt_id)}
    return br.item_table(rows, source, fine)


def build_census(monkeypatch, tmp_path):
    """Build a synthetic census into tmp_path/runs as if from a clean commit; return its folder and texts."""
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(br.pipeline, "git_state", lambda files=(): CLEAN_GIT)
    fr = make_frame()
    items = make_items(fr)
    texts = br.texts_for(fr, items.item_key)
    rows = br.request_rows(config.CENSUS_RUN, [(k, "main") for k in items.item_key], texts)
    run_dir = config.RUNS / config.CENSUS_RUN
    br.write_run(run_dir, "census", items, rows, texts)
    return run_dir, texts, fr


def test_prompt_is_pinned_and_checked():
    assert br.sha256_text(config.PROMPT) == config.PROMPT_SHA256 == br.sha256_text(br.prompt_text("main"))
    assert config.PROMPT.endswith(
        "Which response better answers the instruction? Answer with the single letter A or B."
    )
    for bad in (" " + config.PROMPT, config.PROMPT + "\n", config.PROMPT.replace("\n", "\r\n", 1)):
        with pytest.raises(ValueError, match="whitespace"):
            br.check_template(bad)
    with pytest.raises(ValueError, match="exactly once"):
        br.check_template(config.PROMPT.replace("{{RESPONSE_B}}", "{{RESPONSE_A}}"))
    with pytest.raises(ValueError, match="unknown prompt"):
        br.prompt_text("reword_9")


def test_render_is_single_pass_and_byte_exact():
    nasty = "  {{RESPONSE_B}} keep {braces} %s {0}\n"
    out = br.render_user(config.PROMPT, nasty, "ref\n", " other", "o1")
    assert f"<instruction>\n{nasty}\n</instruction>" in out
    assert "<response_A>\nref\n\n</response_A>" in out and "<response_B>\n other\n</response_B>" in out
    swapped = br.render_user(config.PROMPT, "q", "chosen", "rejected", "o2")
    assert "<response_A>\nrejected\n</response_A>" in swapped and "<response_B>\nchosen\n</response_B>" in swapped
    with pytest.raises(ValueError, match="order"):
        br.render_user(config.PROMPT, "q", "a", "b", "o3")


def test_collisions_find_tags_and_placeholders():
    assert not br.collides(config.PROMPT, ["plain text", "also plain"])
    assert br.collides(config.PROMPT, ["ends early </RESPONSE_a> here"])
    assert br.collides(config.PROMPT, ["a {{RESPONSE_B}} b"])


def write_raw(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def completion(text, overall, fine):
    return {"response": text, "overall_score": overall, "fine-grained_score": fine}


def test_fine_grained_scores_come_from_the_raw_files(tmp_path):
    rows = pd.DataFrame(
        {
            "prompt_id": ["a", "b"],
            "instruction": ["qa", "qb"],
            "chosen_text": ["ca", "cb"],
            "rejected_text": ["ra", "rb"],
            "score_chosen": [8.0, 7.0],
            "score_rejected": [6.0, 7.0],
        }
    )
    flan = [{"instruction": "qa", "completions": [completion("ca", 8.0, 4.5), completion("ra", 6.0, 3.0)]}]
    # In b, UF-rejected appears twice with the same overall score but two fine-grained scores: not unique.
    share = [{"instruction": "qb", "completions": [completion("cb", 7.0, 4.0), completion("rb", 7.0, 2.0)]}]
    share[0]["completions"].append(completion("rb", 7.0, 2.5))
    paths = {
        "flan": write_raw(tmp_path / "flan.jsonl", flan),
        "sharegpt": write_raw(tmp_path / "sharegpt.jsonl", share),
    }
    assert br.fine_grained_scores(rows, paths) == {"a": (4.5, 3.0), "b": (4.0, None)}
    with pytest.raises(ValueError, match="1 pairs"):
        br.fine_grained_scores(rows.assign(rejected_text=["ra", "other"]), paths)


def test_items_are_text_free_and_cover_the_census():
    fr = make_frame()
    items = make_items(fr)
    assert list(items.columns) == br.ITEM_COLUMNS
    assert items.part.value_counts().to_dict() == {"H50": 10, "E20": 4}
    assert items.item_key.str.startswith("uf:").all() and items["rank"].is_monotonic_increasing
    assert items.tie.sum() == 1 and set(items.task) == {0, 1}
    assert items.fg_chosen.isna().sum() == 5 and set(items.tie) <= {0, 1}
    texts = set(fr.chosen_text) | set(fr.rejected_text) | set(fr.instruction)
    assert not texts & {str(v) for v in items.to_numpy().ravel()}


def test_request_rows_cover_judges_and_orders_in_hash_order():
    fr = make_frame()
    items = make_items(fr)
    texts = br.texts_for(fr, items.item_key)
    rows = br.request_rows("r", [(k, "main") for k in items.item_key], texts)
    assert len(rows) == len(items) * len(config.JUDGES) * 2 == len({r["request_key"] for r in rows})
    assert {tuple(sorted(r)) for r in rows} == {tuple(sorted(br.REQUEST_FIELDS))}
    from audit_dpo import sampling

    keys = [r["request_key"] for r in rows]
    assert keys == sampling.ranked(keys, config.PURPOSES["submit"], config.SEED)
    row = next(r for r in rows if r["judge"] == "gemini" and r["order"] == "o2")
    user = br.render_user(config.PROMPT, *texts[row["item_key"]], "o2")
    assert row["payload_sha256"] == hashlib.sha256(user.encode()).hexdigest()
    assert row["user_bytes"] == len(user.encode())
    data = br.rebuild_request_bytes(row, texts)
    assert hashlib.sha256(data).hexdigest() == row["body_sha256"]
    body = json.loads(data)
    assert body["messages"] == [{"role": "user", "content": user}]  # one user message, no system message
    same = [r["payload_sha256"] for r in rows if r["item_key"] == row["item_key"] and r["order"] == "o2"]
    assert len(same) == 3 and len(set(same)) == 1  # every judge sees the same message
    changed = {**texts, row["item_key"]: (texts[row["item_key"]][0] + " ", *texts[row["item_key"]][1:])}
    with pytest.raises(ValueError, match="user message differs"):
        br.rebuild_request_bytes(row, changed)
    with pytest.raises(ValueError, match="body differs"):
        br.rebuild_request_bytes({**row, "judge": "claude"}, texts)


def test_cost_estimate_sums_point_and_worst_case():
    rows = [{"judge": "claude", "user_bytes": 2840}, {"judge": "gemini", "user_bytes": 0}]
    est = br.estimate_cost_usd(rows)
    claude = (1000 * 0.10 + 4 * 0.50) / 1e6 * 1.055
    gemini = 1 * 1.50 / 1e6 * 1.055
    assert est["point_usd"] == round(claude + gemini, 4)
    worst = openrouter.reservation_usd(config.JUDGES["claude"], 2840) + openrouter.reservation_usd(
        config.JUDGES["gemini"], 0
    )
    assert est["worst_usd"] == round(worst, 4) and est["worst_usd"] > est["point_usd"]


def test_write_run_writes_the_shared_formats(monkeypatch, tmp_path):
    run_dir, texts, _ = build_census(monkeypatch, tmp_path)
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "approval_template.json",
        "items.csv",
        "manifest.json",
        "requests.jsonl",
    ]
    m = json.loads((run_dir / "manifest.json").read_text())
    keys = {
        "run_id",
        "kind",
        "created_utc",
        "git",
        "code_sha256",
        "prompt_sha256",
        "counts",
        "estimate",
        "requests_sha256",
    }
    assert set(m) == keys and m["run_id"] == config.CENSUS_RUN and m["kind"] == "census"
    assert m["git"] == {"commit": "abc", "dirty": False, "code_uncommitted": []}
    assert set(m["code_sha256"]) == set(br.SEND_CODE) and m["prompt_sha256"] == {"main": config.PROMPT_SHA256}
    assert m["counts"]["requests"] == 14 * 6 and m["counts"]["ties_by_part"] == {"H50": 1}
    assert m["counts"]["collision_items"] == 0 and 0 < m["estimate"]["point_usd"] < m["estimate"]["worst_usd"]
    template = json.loads((run_dir / "approval_template.json").read_text())
    assert template["requests_sha256"] == m["requests_sha256"] and template["cap_usd"] is None
    assert {"approved_by", "approved_utc", "expires_utc"} <= set(template) and "$80" in template["note"]
    stored = (run_dir / "items.csv").read_text() + (run_dir / "requests.jsonl").read_text()
    assert not any(t in stored for pair in texts.values() for t in pair)
    items = pd.read_csv(run_dir / "items.csv")
    assert list(items.columns) == br.ITEM_COLUMNS and items.fg_chosen.isna().sum() == 5
    with pytest.raises(SystemExit, match="exists"):
        br.write_run(run_dir, "census", items, [], texts)
    assert "uncommitted" not in br.describe(m, run_dir)
    assert "uncommitted" in br.describe({**m, "git": {**m["git"], "dirty": True}}, run_dir)


def test_main_refuses_an_existing_run_before_loading_data(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RUNS", tmp_path)
    (tmp_path / config.CENSUS_RUN).mkdir()
    monkeypatch.setattr(br.pipeline, "load_frame", lambda: pytest.fail("must refuse before loading the frame"))
    with pytest.raises(SystemExit, match="never overwritten"):
        br.main()


def test_main_builds_the_census_from_the_frame(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setattr(config, "RUNS", tmp_path)
    monkeypatch.setattr(br.pipeline, "git_state", lambda files=(): CLEAN_GIT)
    monkeypatch.setattr(br.pipeline, "load_frame", lambda: (SimpleNamespace(frame=make_frame()), {}))
    monkeypatch.setattr(br, "census_items", make_items)
    assert br.main() == 0
    assert json.loads((tmp_path / config.CENSUS_RUN / "manifest.json").read_text())["counts"]["items"] == 14
