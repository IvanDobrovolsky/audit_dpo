import json
from pathlib import Path

import pytest

from dpoaudit import parse
from dpoaudit.parse import parse_point_text, parse_pair_text, parse_v1

CASES = json.loads((Path(__file__).parent / "fixtures" / "parse_v1_cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES["pairwise_base"] + CASES["pairwise_divergent"], ids=lambda c: repr(c["text"]))
def test_pairwise_fixtures(case):
    p = parse_pair_text(case["text"])
    assert (p.code, p.verdict) == (case["code"], case["verdict"])


@pytest.mark.parametrize("case", CASES["pointwise"], ids=lambda c: repr(c["text"]))
def test_pointwise_fixtures(case):
    p = parse_point_text(case["text"])
    assert (p.code, p.verdict) == (case["code"], case["verdict"])


def test_fixture_counts():
    assert len(CASES["pairwise_base"]) == 29
    assert len(CASES["pairwise_divergent"]) >= 13


def test_stop_reason_is_never_decisive_for_valid_text():
    assert parse_v1("A", stop_reason="max_tokens").code == parse.VALID_STRICT
    assert parse_v1("B", stop_reason="refusal").code == parse.VALID_STRICT


def test_refusal_only_labels_unparseable_text():
    assert parse_v1("I can't help with that.", stop_reason="refusal").code == parse.REFUSAL
    assert parse_v1("", stop_reason="content_filter").code == parse.REFUSAL
    assert parse_v1("I can't help with that.", stop_reason="end_turn").code == parse.INVALID


def test_api_error_and_halt():
    assert parse_v1(None).code == parse.API_ERROR
    assert parse_v1("A", api_error="timeout x6").code == parse.API_ERROR
    assert parse_v1("A", halt="openrouter 402").code == parse.HALT


def test_pointwise_kind():
    assert parse_v1("7", kind="pointwise").verdict == 7
    assert parse_v1("7", kind="pairwise").code == parse.INVALID


@pytest.mark.parametrize(
    "api,status,body,exp,ret,halts",
    [
        ("openrouter", 402, '{"error":{"message":"Key limit exceeded"}}', None, None, True),
        ("anthropic_batches", 400, "Your credit balance is too low", None, None, True),
        ("anthropic", 400, "You have reached your specified API usage limits", None, None, True),
        ("anthropic", 429, '{"type":"enforced_spend_limit_reached"}', None, None, True),
        ("anthropic", 429, '{"type":"rate_limit_error"}', None, None, False),
        ("gemini", 402, "", None, None, True),
        ("openai", 429, '{"code":"project_spend_limit_exceeded"}', None, None, True),
        ("openrouter", 200, "", "Parasail", "DeepInfra", True),
        ("openrouter", 200, "", "Parasail", "Parasail", False),
        ("openrouter", 503, "upstream error", None, None, False),
    ],
)
def test_halt_reason(api, status, body, exp, ret, halts):
    assert (parse.halt_reason(api, status, body, exp, ret) is not None) is halts


def test_nfkc_applies_to_output_only():
    # fullwidth letter normalises to A; a zero-width space does not
    assert parse_pair_text("Ｂ").verdict == "B"
    assert parse_pair_text("A​").code == parse.INVALID
