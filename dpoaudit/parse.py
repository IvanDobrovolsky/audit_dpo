"""``parse_v1``: from a judge's raw output to a verdict.

Rules are in docs/protocol.md v1.2 §4; halt codes are in docs/providers.md v1.2 §4.

Pairwise outputs (NFKC applied to the output only):
- STRICT: the whole output is the verdict letter, optionally after ``Response``/``Answer``/
  ``Verdict`` (optional colon), optionally in bold (``**``), optionally followed by a period.
- LEAD: the output starts like STRICT, the letter is followed by whitespace, ``. : , ; ) ] !`` or
  the end, and the rest of the output never names the other letter as a standalone word.
- Anything else is INVALID. Frozen decisions: lowercase letters, ``(A)``, quoted ``'B'`` and other
  prefixes (``Assistant A``, ``The answer is A``) are INVALID.

Pointwise outputs: the same shape for an integer 1-10 (prefixes add ``Score``), optional ``/10``;
LEAD requires that no other digit follows.

Outcome codes: VALID_STRICT, VALID_LEAD, INVALID, REFUSAL, API_ERROR, HALT.
- HALT: a spend-limit response or a wrong provider; never retried, never coded X, stops the stage.
- API_ERROR: no usable response after the transport attempts.
- The text decides validity. ``stop_reason`` is logged and never decisive; it is used only to label
  an unparseable output as REFUSAL (Anthropic ``refusal``, OpenAI-style ``content_filter``).
- No content retries: INVALID, REFUSAL and API_ERROR become X in the analysis.
"""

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
_POINT_PFX = r"(?:(?:Response|Answer|Verdict|Score|Rating)" + _B + r"\s*:?\s*" + _B + r"\s*)?"

PAIR_STRICT = re.compile(r"\A\s*" + _B + _PAIR_PFX + r"([AB])" + _B + r"\s*\.?\s*" + _B + r"\s*\Z")
PAIR_LEAD = re.compile(r"\A\s*" + _B + _PAIR_PFX + r"([AB])" + _B + r"(?=[\s.:,;)\]!]|\Z)")
POINT_STRICT = re.compile(r"\A\s*" + _B + _POINT_PFX + r"(10|[1-9])" + _B + r"\s*(?:/\s*10)?\s*\.?\s*" + _B + r"\s*\Z")
POINT_LEAD = re.compile(r"\A\s*" + _B + _POINT_PFX + r"(10|[1-9])(?![\d.,]\d)" + _B + r"(?:\s*/\s*10)?")

REFUSAL_STOP_REASONS = frozenset({"refusal", "content_filter"})


@dataclass(frozen=True)
class Parsed:
    code: str
    verdict: str | int | None = None
    detail: str = ""

    @property
    def valid(self) -> bool:
        return self.code in VALID_CODES


def _norm(text: str | None) -> str:
    return unicodedata.normalize("NFKC", text or "")


def parse_pair_text(text: str | None) -> Parsed:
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


def parse_point_text(text: str | None) -> Parsed:
    t = _norm(text)
    m = POINT_STRICT.match(t)
    if m:
        return Parsed(VALID_STRICT, int(m.group(1)))
    m = POINT_LEAD.match(t)
    if m:
        if not re.search(r"\d", t[m.end() :]):
            return Parsed(VALID_LEAD, int(m.group(1)))
        return Parsed(INVALID, None, "more digits follow")
    return Parsed(INVALID)


def halt_reason(
    api: str,
    http_status: int | None,
    error_text: str | None = None,
    expected_provider: str | None = None,
    returned_provider: str | None = None,
) -> str | None:
    """A halt reason for spend-limit responses and wrong providers, else None."""
    body = (error_text or "").lower()
    if expected_provider is not None and returned_provider is not None and returned_provider != expected_provider:
        return f"wrong provider: {returned_provider} != {expected_provider}"
    if api == "openrouter" and http_status == 402:
        return "openrouter 402 (key limit or credits)"
    if api in ("anthropic", "anthropic_batches"):
        if http_status == 400 and ("usage limit" in body or "credit balance" in body):
            return "anthropic 400 usage/credit limit"
        if http_status == 429 and "enforced_spend_limit_reached" in body:
            return "anthropic 429 enforced_spend_limit_reached"
    if api == "gemini" and http_status == 402:
        return "gemini 402"
    if api == "openai" and "project_spend_limit_exceeded" in body:
        return "openai project_spend_limit_exceeded"
    return None


def parse_v1(
    text: str | None,
    *,
    kind: str = "pairwise",
    stop_reason: str | None = None,
    api_error: str | None = None,
    halt: str | None = None,
) -> Parsed:
    """Outcome code and verdict of one attempt. ``kind`` is ``pairwise`` or ``pointwise``."""
    if halt:
        return Parsed(HALT, None, halt)
    if api_error is not None or text is None:
        return Parsed(API_ERROR, None, api_error or "no output")
    p = parse_pair_text(text) if kind == "pairwise" else parse_point_text(text)
    if p.valid:
        return p
    if stop_reason in REFUSAL_STOP_REASONS:
        return Parsed(REFUSAL, None, f"stop_reason={stop_reason}")
    return p
