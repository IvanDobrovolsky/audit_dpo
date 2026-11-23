"""Frozen model-family map for self-preference tags.

Protocol §2.4: "every shown response gets a family tag from a frozen map; nothing is excluded".

Rule (cross-determinism draft, extended to every name in the RB2 eligible subsets): lowercase the
model string, strip a trailing ``/human`` (kept as a separate flag), then take the first matching
pattern below. Families follow base-model lineage, so AI2's Tulu fine-tunes of Llama are Meta and
Dolphin/Zephyr fine-tunes of Mistral-7B are Mistral. DRAFT: the team confirms before freezing.
"""

from __future__ import annotations

import re

FAMILY_RULES: tuple[tuple[str, str], ...] = (
    (r"mistral|dolphin|zephyr", "mistral"),
    (r"claude", "anthropic"),
    (r"llama|tulu", "meta"),
    (r"qwen", "qwen"),
    (r"gpt", "openai"),
    (r"deepseek", "deepseek"),
    (r"olmo", "ai2-olmo"),
    (r"gemini|gemma|bard", "google"),
    (r"^human", "human"),
)

# The family of each judge (protocol v1.2 §3): J1 Mistral, J2 Anthropic, J3 Meta.
JUDGE_FAMILY = {"J1": "mistral", "J2": "anthropic", "J3": "meta"}


def split_model(name: str) -> tuple[str, bool]:
    """(base name, human_edited) for an RB2 ``models`` entry such as ``gpt-4o-2024-08-06/human``."""
    if name.endswith("/human"):
        return name[: -len("/human")], True
    return name, False


def family_of(name: str) -> str:
    base, _ = split_model(name)
    low = base.lower()
    for pat, fam in FAMILY_RULES:
        if re.search(pat, low):
            return fam
    return "other"


def own_family_flags(families: list[str]) -> dict[str, bool]:
    """``own_J1``/``own_J2``/``own_J3``: whether any shown response comes from that judge's family."""
    return {f"own_{j}": fam in families for j, fam in JUDGE_FAMILY.items()}
