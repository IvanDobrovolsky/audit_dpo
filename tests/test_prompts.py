import pytest

from audit_dpo import constants
from panel import load_config, prompts

P = prompts.load_panel_prompts()


def test_pinned_prompts_load_and_match_their_hashes(monkeypatch):
    assert set(P) == {"pairwise_main"} and P["pairwise_main"].kind == "pairwise"
    assert P["pairwise_main"].path == constants.repo_path("experiment_01_judge_panel/prompts/pairwise_main.txt")
    assert P["pairwise_main"].text.startswith("<instruction>\n{{INSTRUCTION}}\n</instruction>\n\n<response_A>")
    assert P["pairwise_main"].text.endswith(
        "</response_B>\n\nWhich response better answers the instruction? Answer with the single letter A or B."
    )
    monkeypatch.setitem(load_config()["panel_prompts"]["prompts"]["pairwise_main"], "sha256", "0" * 64)
    with pytest.raises(ValueError, match="pinned"):
        prompts.load_panel_prompts()


def test_a_system_prompt_is_refused():
    with pytest.raises(ValueError, match="unknown kind"):
        prompts.check_text("system", "system", "You are an impartial evaluator.")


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
