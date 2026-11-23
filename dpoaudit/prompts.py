"""Load and check the judge-panel v2.0 prompts pinned in ``constants.yaml`` (protocol v1.2 §2.4, §2.5, §4).

Each prompt is a plain-text file with no leading or trailing whitespace, so the file's SHA-256 is the
SHA-256 of the message text. Loading checks the pinned hash and the placeholders each kind of prompt
must contain, so a prompt cannot change silently between the dry run and a paid run.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from . import constants
from .render import DATE_MARKERS, PAIRWISE_FIELDS, PLACEHOLDER_RE, POINTWISE_FIELDS

# Placeholders each kind of prompt must contain, exactly once each.
REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "system": (),
    "pairwise": PAIRWISE_FIELDS,
    "pointwise": POINTWISE_FIELDS,
    "filler": (),
}


@dataclass(frozen=True)
class Prompt:
    """One pinned prompt file.

    Attributes:
        prompt_id: Key under ``panel_prompts.prompts`` in ``constants.yaml``.
        kind: ``system``, ``pairwise``, ``pointwise`` or ``filler``.
        role: What the prompt is for in the protocol.
        text: The message text, byte-exact.
        sha256: SHA-256 of the file.
        path: Absolute path of the file.
    """

    prompt_id: str
    kind: str
    role: str
    text: str
    sha256: str
    path: Path


def check_text(prompt_id: str, kind: str, text: str) -> None:
    """Raise ``ValueError`` if a prompt's text breaks the rules for its kind.

    Args:
        prompt_id: Name used in the error message.
        kind: One of the keys of ``REQUIRED_FIELDS``.
        text: The prompt text.

    Raises:
        ValueError: On an unknown kind, surrounding whitespace, a carriage return, wrong placeholders, or a
            vendor date marker in the system prompt.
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
    """Load every judge-panel prompt pinned in ``constants.yaml``.

    Args:
        verify: If True, each file's SHA-256 must equal its pin.

    Returns:
        Prompts keyed by prompt id.

    Raises:
        ValueError: If a hash differs from its pin or a text breaks ``check_text``.
    """
    config = constants.load()["panel_prompts"]
    prompt_dir = constants.repo_path(config["dir"])
    prompts = {}
    for prompt_id, spec in config["prompts"].items():
        path = (prompt_dir / spec["file"]).resolve()
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if verify and digest != spec["sha256"]:
            raise ValueError(f"{prompt_id}: sha256 {digest} != pinned {spec['sha256']}")
        text = raw.decode("utf-8")
        check_text(prompt_id, spec["kind"], text)
        prompts[prompt_id] = Prompt(prompt_id, spec["kind"], spec["role"], text, digest, path)
    return prompts


def pad_response(response: str, filler: str) -> str:
    """Return ``response`` with the padding filler appended after a blank line (padding probe, protocol v1.2 §2.4).

    Args:
        response: The response text, unchanged.
        filler: The pinned filler text.

    Returns:
        The padded response.
    """
    return f"{response}\n\n{filler}"
