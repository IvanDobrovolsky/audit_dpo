"""Hash-ranked sampling without a random-number generator."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

from .constants import SEED


def hash_hex(purpose: str, key: str, seed: str = SEED) -> str:
    """Return the hex SHA-256 of ``seed|purpose|key``, the rank of ``key`` under ``purpose``."""
    return hashlib.sha256((seed + "|" + purpose + "|" + key).encode("utf-8")).hexdigest()


def hash_int(purpose: str, key: str, seed: str = SEED) -> int:
    """Return ``hash_hex`` as an integer."""
    return int(hash_hex(purpose, key, seed), 16)


def ranked(keys: Iterable[str], purpose: str, seed: str = SEED) -> list[str]:
    """Return the keys sorted by ascending hash; raise ValueError if a key repeats."""
    keys = list(keys)
    if len(set(keys)) != len(keys):
        raise ValueError("sampling keys must be unique")
    return sorted(keys, key=lambda k: (hash_hex(purpose, k, seed), k))


def draw(keys: Iterable[str], purpose: str, n: int, seed: str = SEED) -> list[str]:
    """Return the first ``n`` keys by hash rank, so a larger draw starts with this one; raise if the pool is short."""
    order = ranked(keys, purpose, seed)
    if len(order) < n:
        raise ValueError(f"{purpose}: pool has only {len(order)} keys, need {n}")
    return order[:n]
