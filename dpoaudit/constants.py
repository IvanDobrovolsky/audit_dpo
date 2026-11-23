"""Access to ``dpoaudit/constants.yaml``, the single home for pipeline constants (protocol v1.2 §8).

Code never hard-codes a pin, sample size, seed or threshold; it reads them from here so that the
frozen bundle has one place to hash.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONSTANTS_PATH = Path(__file__).resolve().parent / "constants.yaml"


@lru_cache(maxsize=1)
def load() -> dict[str, Any]:
    """Parsed constants (cached; treat as read-only)."""
    with open(CONSTANTS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def constants_sha256() -> str:
    return hashlib.sha256(CONSTANTS_PATH.read_bytes()).hexdigest()


def repo_path(rel: str | Path) -> Path:
    """Absolute path of a repository-relative path."""
    return REPO_ROOT / rel


def seed() -> str:
    return load()["seed"]
