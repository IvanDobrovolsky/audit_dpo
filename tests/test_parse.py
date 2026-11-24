import json
from pathlib import Path

from audit_dpo import parse
from audit_dpo.parse import parse_pair_text, parse_v1

CASES = json.loads((Path(__file__).parent / "fixtures" / "parse_v1_cases.json").read_text(encoding="utf-8"))


def test_pair_text():
    want = {c["text"]: (c["code"], c["verdict"]) for c in CASES["pairwise_base"] + CASES["pairwise_divergent"]}
    want["A\u200b"] = (parse.INVALID, None)  # NFKC maps fullwidth letters to ASCII but keeps a zero-width space
    parsed = {t: parse_pair_text(t) for t in want}
    assert {t: (p.code, p.verdict) for t, p in parsed.items()} == want


def test_parse_v1_codes():
    assert parse_v1("A", stop_reason="max_tokens").code == parse.VALID_STRICT
    assert parse_v1("B", stop_reason="refusal").code == parse.VALID_STRICT
    assert parse_v1("I can't help with that.", stop_reason="refusal").code == parse.REFUSAL
    assert parse_v1("", stop_reason="content_filter").code == parse.REFUSAL
    assert parse_v1("I can't help with that.", stop_reason="end_turn").code == parse.INVALID
    assert parse_v1(None).code == parse.API_ERROR
    assert parse_v1("A", api_error="timeout x6").code == parse.API_ERROR
    assert parse_v1("A", halt="openrouter 402").code == parse.HALT


def test_an_empty_halt_reason_still_halts():
    assert parse_v1("A", halt="").code == parse.HALT
