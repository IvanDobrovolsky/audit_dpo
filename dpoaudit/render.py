"""Frozen judge templates, request rendering and request identity (protocol v1.2 §4, §5).

Rendering rules (§4):
- One regex pass fills each placeholder exactly once; no ``str.format`` and no Jinja, so content
  can never be re-substituted.
- Content is inserted byte-exact: no strip, no normalisation.
- S0 excludes items whose content contains a template delimiter (case-insensitive) or a placeholder.
- Our own dateless system prompt is always sent; a vendor default prompt (e.g. Mistral's
  ``SYSTEM_PROMPT.txt``, which contains ``{today}``) is never used (asserted).

Orders: ``o1`` puts the reference in slot A, ``o2`` swaps; pointwise requests score one response.

Identity (§5): ``payload_sha256`` covers only what the model sees, i.e. the system and user
messages (``sha256`` of canonical JSON ``{"messages": [...]}``); it is equal across judges and
replicates. ``request_key = sha256(canonical {run_id, replicate, judge, payload_sha256, item_key,
order})`` and doubles as the Anthropic ``custom_id``.
"""

from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from . import constants
from .hashspec import canonical_bytes

PLACEHOLDER_RE = re.compile(r"\{\{(INSTRUCTION|RESPONSE_A|RESPONSE_B|RESPONSE)\}\}")
PAIRWISE_FIELDS = ("INSTRUCTION", "RESPONSE_A", "RESPONSE_B")
POINTWISE_FIELDS = ("INSTRUCTION", "RESPONSE")
ORDERS = ("o1", "o2")
POINTWISE_ORDERS = ("pw-ref", "pw-other")
DATE_MARKERS = ("{today}", "{yesterday}", "{name}")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------- templates
@dataclass(frozen=True)
class Templates:
    system: str
    pairwise: str
    pointwise: str
    sha256: dict

    def check(self) -> None:
        for name, text, fields in (
            ("pairwise", self.pairwise, PAIRWISE_FIELDS),
            ("pointwise", self.pointwise, POINTWISE_FIELDS),
        ):
            found = PLACEHOLDER_RE.findall(text)
            if sorted(found) != sorted(fields):
                raise AssertionError(f"{name} template placeholders {found} != {fields}")
        if PLACEHOLDER_RE.search(self.system):
            raise AssertionError("system prompt contains a placeholder")
        for marker in DATE_MARKERS:
            if marker in self.system:
                raise AssertionError(f"system prompt contains vendor marker {marker}")


def load_templates(template_dir: str | Path | None = None, verify: bool = True) -> Templates:
    c = constants.load()["render"]
    d = constants.repo_path(c["template_dir"]) if template_dir is None else Path(template_dir)
    texts, hashes = {}, {}
    for role, fname in c["templates"].items():
        raw = (d / fname).read_bytes()
        hashes[fname] = hashlib.sha256(raw).hexdigest()
        if verify and hashes[fname] != c["template_sha256"][fname]:
            raise AssertionError(f"{fname}: sha256 {hashes[fname]} != frozen {c['template_sha256'][fname]}")
        text = raw.decode("utf-8")
        if text != text.strip() or "\r" in text:
            raise AssertionError(f"{fname}: leading/trailing whitespace or CR")
        texts[role] = text
    t = Templates(texts["system"], texts["pairwise"], texts["pointwise"], hashes)
    t.check()
    return t


def assert_not_vendor_prompt(system: str, vendor_prompt: str | None = None) -> None:
    """The system message must be ours: no vendor default text and no date markers."""
    if vendor_prompt is not None and (system == vendor_prompt or vendor_prompt.strip() in system):
        raise AssertionError("vendor default system prompt in use")
    for marker in DATE_MARKERS:
        if marker in system:
            raise AssertionError(f"system message contains {marker}")


# ------------------------------------------------------------------------------- rendering
def render(template: str, values: dict[str, str]) -> str:
    """Fill each placeholder exactly once in a single regex pass; values are inserted verbatim."""
    found = PLACEHOLDER_RE.findall(template)
    if len(found) != len(set(found)) or set(found) != set(values):
        raise AssertionError(f"template placeholders {found} do not match values {sorted(values)}")
    return PLACEHOLDER_RE.sub(lambda m: values[m.group(1)], template)


def collisions(text: str, delimiters: list[str] | None = None, case_sensitive: bool = False) -> list[str]:
    """Delimiters and placeholders found in one content string.

    The exclusion rule is case-insensitive (conservative, e.g. it also catches C#'s ``Task<Response>``);
    ``case_sensitive=True`` is reported alongside for the team's decision.
    """
    delims = constants.load()["render"]["delimiters"] if delimiters is None else delimiters
    if case_sensitive:
        hits = [d for d in delims if d in text]
    else:
        low = text.lower()
        hits = [d for d in delims if d.lower() in low]
    hits += ["placeholder:" + m.group(0) for m in PLACEHOLDER_RE.finditer(text)]
    return hits


def item_collisions(instruction: str, *responses: str, case_sensitive: bool = False) -> list[str]:
    hits: list[str] = []
    for field, text in (("instruction", instruction), *((f"response{i}", r) for i, r in enumerate(responses, 1))):
        hits += [f"{field}:{x}" for x in collisions(text, case_sensitive=case_sensitive)]
    return hits


def render_pairwise(t: Templates, instruction: str, reference: str, other: str, order: str) -> str:
    if order == "o1":
        a, b = reference, other
    elif order == "o2":
        a, b = other, reference
    else:
        raise ValueError(order)
    return render(t.pairwise, {"INSTRUCTION": instruction, "RESPONSE_A": a, "RESPONSE_B": b})


def render_pointwise(t: Templates, instruction: str, response: str) -> str:
    return render(t.pointwise, {"INSTRUCTION": instruction, "RESPONSE": response})


# ------------------------------------------------------------------------------- identity
def messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def payload_sha256(system: str, user: str) -> str:
    return hashlib.sha256(canonical_bytes({"messages": messages(system, user)})).hexdigest()


def request_key(run_id: str, replicate: int, judge: str, payload_sha: str, item_key: str, order: str) -> str:
    rec = {
        "run_id": run_id,
        "replicate": replicate,
        "judge": judge,
        "payload_sha256": payload_sha,
        "item_key": item_key,
        "order": order,
    }
    return hashlib.sha256(canonical_bytes(rec)).hexdigest()


# ------------------------------------------------------------------------------- request bodies
def request_body(judge: str, system: str, user: str) -> dict:
    """The exact API body for one call (no keys, no headers). Spec: protocol v1.2 §5 + docs/providers.md v1.2 §7."""
    c = constants.load()
    spec = c["judges"][judge]
    max_tokens = c["max_tokens"]
    if spec["api"] == "anthropic_batches":
        return {
            "model": spec["model"],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
    if spec["api"] == "openrouter":
        return {
            "model": spec["model"],
            "messages": messages(system, user),
            "temperature": 0,
            "top_p": 1,
            "top_k": 0,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            "repetition_penalty": 1,
            "seed": spec["seed"],
            "max_tokens": max_tokens,
            "logprobs": True,
            "top_logprobs": spec["top_logprobs"],
            "provider": copy.deepcopy(spec["provider"]),
            "plugins": [{"id": "context-compression", "enabled": False}],
        }
    raise ValueError(f"unknown api {spec['api']!r} for {judge}")


def anthropic_batch_entry(request_key_hex: str, body: dict) -> dict:
    if not re.fullmatch(r"[a-f0-9]{64}", request_key_hex):
        raise ValueError("custom_id must be 64 lowercase hex characters")
    return {"custom_id": request_key_hex, "params": body}
