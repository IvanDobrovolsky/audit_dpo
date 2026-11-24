"""Seeded random draws without a random-number generator: keys are ranked by the SHA-256 of seed|purpose|key."""

import hashlib
from collections.abc import Iterable

from .config import SEED


def hash_hex(purpose: str, key: str) -> str:
    """Return the hex SHA-256 of ``SEED|purpose|key``, the rank of ``key`` under ``purpose``."""
    return hashlib.sha256(f"{SEED}|{purpose}|{key}".encode()).hexdigest()


def hash_int(purpose: str, key: str) -> int:
    """Return ``hash_hex`` as an integer."""
    return int(hash_hex(purpose, key), 16)


def draw(keys: Iterable[str], purpose: str, n: int) -> list[str]:
    """Return the ``n`` keys of lowest hash, lowest first, so a larger draw starts with this one; stop if too few."""
    order = sorted(keys, key=lambda key: hash_hex(purpose, key))
    if len(order) < n:
        raise ValueError(f"{purpose}: pool has only {len(order)} keys, need {n}")
    return order[:n]
