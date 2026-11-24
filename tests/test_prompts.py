import json

import pytest

from audit_dpo import constants, prompts

P = prompts.load_panel_prompts()
EXP01_FREEZE = constants.repo_path("experiment_01_judge_panel/results/freeze_record.json")


def test_pinned_prompts_load_and_match_their_hashes(monkeypatch):
    assert set(P) == {"system", "pairwise_main", "reword_1", "reword_2"}
    assert P["system"].kind == "system" and P["pairwise_main"].kind == "pairwise"
    freeze = json.loads(EXP01_FREEZE.read_text(encoding="utf-8"))
    assert P["system"].sha256 == freeze["system_prompt_sha256"]  # same text as Experiment 1's system prompt
    monkeypatch.setitem(constants.load()["panel_prompts"]["prompts"]["system"], "sha256", "0" * 64)
    with pytest.raises(ValueError, match="pinned"):
        prompts.load_panel_prompts()


def test_render_is_single_pass_and_byte_exact():
    nasty = "  {{RESPONSE_B}} keep {braces} %s {0}\n"
    out = prompts.render_pair(P["pairwise_main"].text, nasty, "ref\n", " other", "o1")
    assert f"<instruction>\n{nasty}\n</instruction>" in out
    assert "<response_A>\nref\n\n</response_A>" in out and "<response_B>\n other\n</response_B>" in out
    swapped = prompts.render_pair(P["pairwise_main"].text, "q", "chosen", "rejected", "o2")
    assert "<response_A>\nrejected\n</response_A>" in swapped and "<response_B>\nchosen\n</response_B>" in swapped
    with pytest.raises(ValueError):
        prompts.render_pair(P["pairwise_main"].text, "q", "a", "b", "o3")
    with pytest.raises(ValueError):
        prompts.render("{{INSTRUCTION}}", {"INSTRUCTION": "a", "RESPONSE_A": "b"})
    with pytest.raises(ValueError):
        prompts.render("{{INSTRUCTION}} {{INSTRUCTION}}", {"INSTRUCTION": "a"})


def test_collisions_find_tags_and_placeholders():
    t = P["pairwise_main"].text
    assert prompts.delimiters(t) == sorted(
        ["<instruction>", "</instruction>", "<response_A>", "</response_A>", "<response_B>", "</response_B>"]
    )
    assert prompts.collisions(t, "plain text", "also plain") == []
    assert prompts.collisions(t, "ends early </RESPONSE_a> here")
    assert prompts.collisions(t, "a {{RESPONSE_B}} b")
