import json
import re

import pytest

from dpoaudit import constants, render

T = render.load_templates()
EXP01_FREEZE = constants.repo_path("experiment_01_judge_panel/results/freeze_record.json")


def test_templates_are_the_ones_experiment1_sent():
    """The pairwise template and system prompt are byte-identical to those frozen by Experiment 1."""
    freeze = json.loads(EXP01_FREEZE.read_text(encoding="utf-8"))
    assert T.sha256["user_pairwise.txt"] == freeze["template_sha256"]
    assert T.sha256["system.txt"] == freeze["system_prompt_sha256"]
    assert "even if only slightly" not in T.pairwise
    assert T.pointwise.endswith(
        "What is the overall quality score of the response? Answer with a single integer from 1 to 10 and nothing else."
    )


def test_template_hashes_frozen():
    assert T.sha256 == constants.load()["render"]["template_sha256"]


def test_single_pass_no_resubstitution_and_byte_exact():
    nasty = "  {{RESPONSE_B}} keep {braces} %s {0}\n"
    out = render.render_pairwise(T, nasty, "ref\n", " other", "o1")
    assert f"<instruction>\n{nasty}\n</instruction>" in out
    assert "<response_A>\nref\n\n</response_A>" in out and "<response_B>\n other\n</response_B>" in out
    assert out.count("{{RESPONSE_B}}") == 1


def test_orders_swap():
    o1 = render.render_pairwise(T, "q", "REF", "OTH", "o1")
    o2 = render.render_pairwise(T, "q", "REF", "OTH", "o2")
    assert "<response_A>\nREF\n</response_A>" in o1 and "<response_B>\nOTH\n</response_B>" in o1
    assert "<response_A>\nOTH\n</response_A>" in o2 and "<response_B>\nREF\n</response_B>" in o2
    assert len(o1.encode()) == len(o2.encode())


def test_pointwise_render():
    out = render.render_pointwise(T, "q", "resp")
    assert "<response>\nresp\n</response>" in out and "{{" not in out


def test_render_rejects_template_mismatch():
    with pytest.raises(AssertionError):
        render.render("{{INSTRUCTION}} {{INSTRUCTION}}", {"INSTRUCTION": "x"})
    with pytest.raises(AssertionError):
        render.render("{{INSTRUCTION}}", {"INSTRUCTION": "x", "RESPONSE": "y"})


def test_collisions():
    assert render.collisions("ok text") == []
    assert render.collisions("see </Response_A> here") == ["</response_A>"]
    assert render.collisions("Task<Response> Handle()") == ["<response>"]
    assert render.collisions("Task<Response> Handle()", case_sensitive=True) == []
    assert render.collisions("x {{RESPONSE}} y") == ["placeholder:{{RESPONSE}}"]
    assert render.item_collisions("q", "a", "<instruction>") == ["response2:<instruction>"]


def test_identity():
    p = render.payload_sha256(T.system, "u")
    assert re.fullmatch(r"[0-9a-f]{64}", p)
    k = {
        render.request_key("r", rep, j, p, "uf:x", o)
        for rep in (1, 2)
        for j in ("J1", "J2", "J3")
        for o in ("o1", "o2")
    }
    assert len(k) == 12
    assert render.request_key("r", 1, "J1", p, "uf:x", "o1") == render.request_key("r", 1, "J1", p, "uf:x", "o1")


def test_request_bodies():
    j2 = render.request_body("J2", T.system, "u")
    assert j2 == {
        "model": "claude-haiku-4-5-20251001",
        "max_tokens": 16,
        "temperature": 0.0,
        "system": T.system,
        "messages": [{"role": "user", "content": "u"}],
    }
    for j, only, price in (("J1", "parasail/bf16", 0.09), ("J3", "novita/bf16", 0.135)):
        b = render.request_body(j, T.system, "u")
        assert b["messages"] == [{"role": "system", "content": T.system}, {"role": "user", "content": "u"}]
        assert (b["temperature"], b["top_p"], b["top_k"], b["seed"], b["max_tokens"], b["top_logprobs"]) == (
            0,
            1,
            0,
            20261002,
            16,
            20,
        )
        assert b["logprobs"] is True and b["repetition_penalty"] == 1
        pv = b["provider"]
        assert pv["only"] == [only] and pv["allow_fallbacks"] is False and pv["require_parameters"] is True
        assert pv["quantizations"] == ["bf16"] and pv["data_collection"] == "deny" and pv["zdr"] is True
        assert pv["max_price"]["prompt"] == price
        assert b["plugins"] == [{"id": "context-compression", "enabled": False}]


def test_batch_entry_custom_id():
    with pytest.raises(ValueError):
        render.anthropic_batch_entry("not-hex", {})
    e = render.anthropic_batch_entry("a" * 64, {"x": 1})
    assert e == {"custom_id": "a" * 64, "params": {"x": 1}}


def test_vendor_prompt_guard():
    render.assert_not_vendor_prompt(T.system, "You are {name}, ... The current date is {today}.")
    with pytest.raises(AssertionError):
        render.assert_not_vendor_prompt("The current date is {today}.")
    with pytest.raises(AssertionError):
        render.assert_not_vendor_prompt("VENDOR", "VENDOR")
