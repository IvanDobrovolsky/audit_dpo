"""Load the shared constants from ``constants.yaml``."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import yaml

from .hashspec import JSON

REPO_ROOT = Path(__file__).resolve().parents[1]
CONSTANTS_PATH = Path(__file__).resolve().parent / "constants.yaml"


@lru_cache(maxsize=1)
def load() -> dict[str, JSON]:
    """Return the parsed constants; the result is cached, so treat it as read-only."""
    with open(CONSTANTS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def constants_sha256() -> str:
    """Return the SHA-256 of ``constants.yaml``."""
    return hashlib.sha256(CONSTANTS_PATH.read_bytes()).hexdigest()


def repo_path(rel: str | Path) -> Path:
    """Return the absolute path of a repository-relative path."""
    return REPO_ROOT / rel


def seed() -> str:
    """Return the hash-sampling seed."""
    return load()["seed"]
