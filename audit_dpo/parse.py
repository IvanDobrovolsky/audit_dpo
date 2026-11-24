"""Parser ``parse_v1``: a judge's pairwise output to an outcome code and a verdict letter."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

PARSER_ID = "parse_v1"

VALID_STRICT = "VALID_STRICT"
VALID_LEAD = "VALID_LEAD"
INVALID = "INVALID"
REFUSAL = "REFUSAL"
API_ERROR = "API_ERROR"
HALT = "HALT"
CODES = (VALID_STRICT, VALID_LEAD, INVALID, REFUSAL, API_ERROR, HALT)
VALID_CODES = (VALID_STRICT, VALID_LEAD)

_B = r"(?:\*\*)?"
_PAIR_PFX = r"(?:(?:Response|Answer|Verdict)" + _B + r"\s*:?\s*" + _B + r"\s*)?"

# STRICT: the whole output is the letter, with an optional Response/Answer/Verdict prefix and final period.
PAIR_STRICT = re.compile(r"\A\s*" + _B + _PAIR_PFX + r"([AB])" + _B + r"\s*\.?\s*" + _B + r"\s*\Z")
# LEAD: the output starts like STRICT and the letter is followed by whitespace, punctuation or the end.
PAIR_LEAD = re.compile(r"\A\s*" + _B + _PAIR_PFX + r"([AB])" + _B + r"(?=[\s.:,;)\]!]|\Z)")

REFUSAL_STOP_REASONS = frozenset({"refusal", "content_filter"})


@dataclass(frozen=True)
class Parsed:
    """One parsed output: outcome code, verdict letter and a detail note."""

    code: str
    verdict: str | None = None
    detail: str = ""

    @property
    def valid(self) -> bool:
        """True for VALID_STRICT and VALID_LEAD."""
        return self.code in VALID_CODES


def _norm(text: str | None) -> str:
    return unicodedata.normalize("NFKC", text or "")


def parse_pair_text(text: str | None) -> Parsed:
    """Return the verdict of a pairwise output by the STRICT rule, then LEAD, else INVALID."""
    t = _norm(text)
    m = PAIR_STRICT.match(t)
    if m:
        return Parsed(VALID_STRICT, m.group(1))
    m = PAIR_LEAD.match(t)
    if m:
        other = "B" if m.group(1) == "A" else "A"
        if not re.search(r"\b" + other + r"\b", t[m.end() :]):
            return Parsed(VALID_LEAD, m.group(1))
        return Parsed(INVALID, None, "names both letters")
    return Parsed(INVALID)


def halt_reason(
    http_status: int | None,
    expected_provider: str | None = None,
    returned_provider: str | None = None,
) -> str | None:
    """Return a halt reason for a spend-limit response (HTTP 402) or a wrong provider, else None."""
    if expected_provider is not None and returned_provider is not None and returned_provider != expected_provider:
        return f"wrong provider: {returned_provider} != {expected_provider}"
    if http_status == 402:
        return "openrouter 402 (key limit or credits)"
    return None


def parse_v1(
    text: str | None,
    *,
    stop_reason: str | None = None,
    api_error: str | None = None,
    halt: str | None = None,
) -> Parsed:
    """Return the outcome code and verdict of one pairwise attempt."""
    if halt is not None:
        return Parsed(HALT, None, halt)
    if api_error is not None or text is None:
        return Parsed(API_ERROR, None, api_error or "no output")
    p = parse_pair_text(text)
    if p.valid:
        return p
    if stop_reason in REFUSAL_STOP_REASONS:
        return Parsed(REFUSAL, None, f"stop_reason={stop_reason}")
    return p
