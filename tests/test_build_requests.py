"""Tests of build_requests.py on 20 synthetic ranked pairs; no data files and no API call."""

import hashlib
import json

import pandas as pd
import pytest

import build_requests as br
import config
import openrouter
from audit_dpo import sampling, ultrafeedback

# By rank: E20 is ranks 0-3, the middle 4-9, H50 10-19.
KINDS = ["conf"] * 4 + ["conf"] * 6 + ["rev"] * 6 + ["conf"] * 2 + ["even", "tie_rev"]
CLEAN_GIT = {"commit": "abc", "dirty": False, "code_uncommitted": [], "code_blobs": {}}
ITEM_COLUMNS = ["item_key", "prompt_id", "part", "rank", "tie", "lc", "lr"]


def make_pairs():
    """Return 20 synthetic ranked pairs whose better answer holds [[good]]; "rev" pairs have it in UF-rejected."""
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
    expected = {"n_rows_raw": n, "n_duplicated_ids": 0, "n_duplicated_rows": 0, "n_pairs": n}
    expected |= {"n_missing_from_selector": 0, "e20": n // 5, "h50": n // 2, "strata_expected": {}}
    return ultrafeedback.rank_pairs(uf, sel, expected)[0]


def build_census(monkeypatch, tmp_path):
    """Build a synthetic census into tmp_path/runs as if from a clean commit; return its folder and texts."""
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(br.provenance, "git_state", lambda files=(): CLEAN_GIT)
    pairs = make_pairs()
    items = br.census_items(pairs)
    texts = br.texts_for(pairs, items.item_key)
    rows = br.request_rows(config.CENSUS_RUN, [(k, "main") for k in items.item_key], texts)
    run_dir = config.RUNS / config.CENSUS_RUN
    br.write_run(run_dir, "census", items, rows, texts)
    return run_dir, texts, pairs


def test_prompt_is_checked(monkeypatch):
    assert br.prompt_text("main") == config.PROMPT
    assert config.PROMPT.endswith(
        "Which response better answers the instruction? Answer with the single letter A or B."
    )
    p = config.PROMPT
    bad = {"space": " " + p, "newline": p + "\n", "cr": p.replace("\n", "\r\n", 1)}
    monkeypatch.setattr(config, "REWORDINGS", bad | {"twice": p.replace("{{RESPONSE_B}}", "{{RESPONSE_A}}")})
    for name in bad:
        with pytest.raises(ValueError, match="whitespace"):
            br.prompt_text(name)
    with pytest.raises(ValueError, match="exactly once"):
        br.prompt_text("twice")
    with pytest.raises(ValueError, match="unknown prompt"):
        br.prompt_text("reword_9")


def test_render_is_single_pass_and_byte_exact():
    nasty = "  {{RESPONSE_B}} keep {braces} %s {0}\n"
    out = br.render_user(config.PROMPT, nasty, "ref\n", " other", "o1")
    assert f"<instruction>\n{nasty}\n</instruction>" in out
    assert "<response_A>\nref\n\n</response_A>" in out and "<response_B>\n other\n</response_B>" in out
    swapped = br.render_user(config.PROMPT, "q", "chosen", "rejected", "o2")
    assert "<response_A>\nrejected\n</response_A>" in swapped and "<response_B>\nchosen\n</response_B>" in swapped


def test_collisions_find_tags_and_placeholders():
    assert not br.collides(config.PROMPT, ["plain text", "also plain"])
    assert br.collides(config.PROMPT, ["ends early </RESPONSE_a> here"])
    assert br.collides(config.PROMPT, ["a {{RESPONSE_B}} b"])


def test_items_are_text_free_and_cover_the_census():
    pairs = make_pairs()
    items = br.census_items(pairs)
    assert list(items.columns) == ITEM_COLUMNS
    assert items.part.value_counts().to_dict() == {"H50": 10, "E20": 4}
    assert items.item_key.str.startswith("uf:").all() and items["rank"].is_monotonic_increasing
    assert items.tie.sum() == 1 and set(items.tie) <= {0, 1}
    texts = set(pairs.chosen_text) | set(pairs.rejected_text) | set(pairs.instruction)
    assert not texts & {str(v) for v in items.to_numpy().ravel()}


def test_request_rows_cover_judges_and_orders_in_hash_order():
    pairs = make_pairs()
    items = br.census_items(pairs)
    texts = br.texts_for(pairs, items.item_key)
    rows = br.request_rows("r", [(k, "main") for k in items.item_key], texts)
    assert len(rows) == len(items) * len(config.JUDGES) * 2 == len({r["request_key"] for r in rows})
    assert {tuple(sorted(r)) for r in rows} == {tuple(sorted(br.REQUEST_FIELDS))}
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
    worst = sum(openrouter.reservation_usd(config.JUDGES[r["judge"]], r["user_bytes"]) for r in rows)
    assert est["worst_usd"] == round(worst, 4) and est["worst_usd"] > est["point_usd"]


def test_write_run_writes_the_shared_formats(monkeypatch, tmp_path):
    run_dir, texts, _ = build_census(monkeypatch, tmp_path)
    names = sorted(p.name for p in run_dir.iterdir())
    assert names == ["approval_template.json", "items.csv", "manifest.json", "requests.jsonl"]
    m = json.loads((run_dir / "manifest.json").read_text())
    keys = {"run_id", "kind", "created_utc", "git", "code_sha256", "prompt_sha256", "counts", "estimate"}
    assert set(m) == keys | {"requests_sha256"} and m["run_id"] == config.CENSUS_RUN and m["kind"] == "census"
    assert m["git"] == {"commit": "abc", "dirty": False, "code_uncommitted": []}
    assert set(m["code_sha256"]) == set(br.SEND_CODE) and m["prompt_sha256"] == {"main": br.sha256_text(config.PROMPT)}
    assert m["counts"]["requests"] == 14 * 6 and m["counts"]["ties_by_part"] == {"H50": 1}
    assert m["counts"]["collision_items"] == 0 and 0 < m["estimate"]["point_usd"] < m["estimate"]["worst_usd"]
    template = json.loads((run_dir / "approval_template.json").read_text())
    assert template["requests_sha256"] == m["requests_sha256"] and template["cap_usd"] is None
    assert {"approved_by", "approved_utc", "expires_utc"} <= set(template) and "$80" in template["note"]
    stored = (run_dir / "items.csv").read_text() + (run_dir / "requests.jsonl").read_text()
    assert not any(t in stored for pair in texts.values() for t in pair)
    assert list(pd.read_csv(run_dir / "items.csv").columns) == ITEM_COLUMNS
    assert "uncommitted" not in br.describe(m, run_dir)
    assert "uncommitted" in br.describe({**m, "git": {**m["git"], "dirty": True}}, run_dir)


def test_main_builds_the_census_from_the_ranked_pairs_once(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RUNS", tmp_path)
    monkeypatch.setattr(br.provenance, "git_state", lambda files=(): CLEAN_GIT)
    monkeypatch.setattr(br.ultrafeedback, "load_ranked_pairs", lambda: (make_pairs(), {}))
    assert br.main() == 0
    assert json.loads((tmp_path / config.CENSUS_RUN / "manifest.json").read_text())["counts"]["items"] == 14
    with pytest.raises(SystemExit, match="never overwritten"):
        br.main()
