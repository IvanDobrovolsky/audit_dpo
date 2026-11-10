import pytest

from dpoaudit import prompts, render

P = prompts.load_panel_prompts()


def test_all_pinned_prompts_load_and_match_their_hashes():
    assert set(P) == {"system", "pairwise_main", "reword_1", "reword_2", "rubric", "pointwise_main", "padding_filler"}


def test_system_and_rubric_are_experiment1_files():
    """The system prompt and the rubric arm reuse Experiment 1's frozen files byte for byte."""
    exp1 = render.load_templates()
    assert P["system"].text == exp1.system
    assert P["rubric"].text == exp1.pairwise


def test_pairwise_variants_differ_only_in_wording():
    """Rewordings keep the rules, the tags and the answer format, so only the question wording varies."""
    rules_and_tags = P["pairwise_main"].text.split("\n\n", 1)[1].rsplit("\n\n", 1)[0]
    for prompt_id in ("reword_1", "reword_2"):
        text = P[prompt_id].text
        assert rules_and_tags in text
        assert text.endswith("Answer with the single letter A or B and nothing else.")
        assert text != P["pairwise_main"].text


def test_primary_prompt_is_rubric_free():
    for aspect in ("Instruction following", "Truthfulness", "Honesty", "Helpfulness"):
        assert aspect not in P["pairwise_main"].text
        assert aspect in P["rubric"].text


def test_check_text_rejects_bad_prompts():
    with pytest.raises(ValueError):
        prompts.check_text("x", "pairwise", "{{INSTRUCTION}} {{RESPONSE_A}}")
    with pytest.raises(ValueError):
        prompts.check_text("x", "system", "Today is {today}.")
    with pytest.raises(ValueError):
        prompts.check_text("x", "filler", "text\n")
    with pytest.raises(ValueError):
        prompts.check_text("x", "unknown", "text")


def test_pad_response_appends_filler_after_blank_line():
    padded = prompts.pad_response("Answer.", P["padding_filler"].text)
    assert padded.startswith("Answer.\n\n") and padded.endswith(P["padding_filler"].text)
