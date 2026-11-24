"""Load the pinned judge prompts and render a pair into one."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from . import constants

PLACEHOLDER_RE = re.compile(r"\{\{(INSTRUCTION|RESPONSE_A|RESPONSE_B)\}\}")
PAIRWISE_FIELDS = ("INSTRUCTION", "RESPONSE_A", "RESPONSE_B")
ORDERS = ("o1", "o2")  # o1: UF-chosen in slot A; o2: UF-chosen in slot B
DATE_MARKERS = ("{today}", "{yesterday}", "{name}")  # vendor system-prompt template markers
TAG_RE = re.compile(r"</?[A-Za-z_]+>")
REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {"system": (), "pairwise": PAIRWISE_FIELDS}


@dataclass(frozen=True)
class Prompt:
    """One pinned prompt file; ``text`` is the file's content, byte-exact."""

    prompt_id: str
    kind: str
    role: str
    text: str
    sha256: str
    path: Path


def check_text(prompt_id: str, kind: str, text: str) -> None:
    """Check a prompt's text against the rules for its kind (``REQUIRED_FIELDS``).

    Raises:
        ValueError: On an unknown kind, outer whitespace, a carriage return, wrong placeholders, or a vendor date
            marker in a system prompt.
    """
    if kind not in REQUIRED_FIELDS:
        raise ValueError(f"{prompt_id}: unknown kind {kind!r}")
    if text != text.strip() or "\r" in text:
        raise ValueError(f"{prompt_id}: leading or trailing whitespace, or a carriage return")
    found = sorted(PLACEHOLDER_RE.findall(text))
    if found != sorted(REQUIRED_FIELDS[kind]):
        raise ValueError(f"{prompt_id}: placeholders {found} != {sorted(REQUIRED_FIELDS[kind])}")
    if kind == "system" and any(marker in text for marker in DATE_MARKERS):
        raise ValueError(f"{prompt_id}: system prompt contains a vendor date marker")


def load_panel_prompts(verify: bool = True) -> dict[str, Prompt]:
    """Load every judge prompt pinned in ``constants.yaml``, keyed by prompt id.

    Args:
        verify: Check each file's SHA-256 against its pin.

    Raises:
        ValueError: If a hash differs from its pin or a text breaks ``check_text``.
    """
    config = constants.load()["panel_prompts"]
    prompt_dir = constants.repo_path(config["dir"])
    out = {}
    for prompt_id, spec in config["prompts"].items():
        path = (prompt_dir / spec["file"]).resolve()
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if verify and digest != spec["sha256"]:
            raise ValueError(f"{prompt_id}: sha256 {digest} != pinned {spec['sha256']}")
        text = raw.decode("utf-8")
        check_text(prompt_id, spec["kind"], text)
        out[prompt_id] = Prompt(prompt_id, spec["kind"], spec["role"], text, digest, path)
    return out


def render(template: str, values: dict[str, str]) -> str:
    """Fill each placeholder in one regex pass, so inserted text is never substituted again.

    Raises:
        ValueError: If the template's placeholders do not match ``values`` one to one.
    """
    found = PLACEHOLDER_RE.findall(template)
    if len(found) != len(set(found)) or set(found) != set(values):
        raise ValueError(f"template placeholders {found} do not match values {sorted(values)}")
    return PLACEHOLDER_RE.sub(lambda m: values[m.group(1)], template)


def render_pair(template: str, instruction: str, chosen: str, rejected: str, order: str) -> str:
    """Render one pairwise prompt; ``o1`` puts the UF-chosen response in slot A, ``o2`` in slot B.

    Raises:
        ValueError: On an unknown order.
    """
    if order == "o1":
        a, b = chosen, rejected
    elif order == "o2":
        a, b = rejected, chosen
    else:
        raise ValueError(f"unknown order {order!r}")
    return render(template, {"INSTRUCTION": instruction, "RESPONSE_A": a, "RESPONSE_B": b})


def delimiters(template: str) -> list[str]:
    """Return the tags a template wraps content in, e.g. ``<instruction>`` and ``</response_B>``."""
    return sorted(set(TAG_RE.findall(template)))


def collisions(template: str, *texts: str) -> list[str]:
    """Return the template tags (case-insensitive) and placeholders found inside any of ``texts``."""
    tags = [t.lower() for t in delimiters(template)]
    hits = []
    for i, text in enumerate(texts):
        low = text.lower()
        hits += [f"text{i}:{t}" for t in tags if t in low]
        hits += [f"text{i}:placeholder" for _ in PLACEHOLDER_RE.finditer(text)]
    return hits


def question_parts(template: str) -> tuple[str, str]:
    """Return the template's text before and after its content block, stripped.

    Raises:
        ValueError: If the template has no ``<instruction>`` ... ``</response_B>`` block around its placeholders.
    """
    # Search from the placeholders: the rules line also names the tags.
    start = template.rfind("<instruction>", 0, template.find("{{INSTRUCTION}}"))
    end = template.find("</response_B>", template.find("{{RESPONSE_B}}"))
    if "{{INSTRUCTION}}" not in template or "{{RESPONSE_B}}" not in template or start < 0 or end < 0:
        raise ValueError("template has no <instruction> ... </response_B> content block")
    return template[:start].strip(), template[end + len("</response_B>") :].strip()
