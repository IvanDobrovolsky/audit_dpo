"""Hash-ranked sampling without a random-number generator."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field

from . import constants


def h(purpose: str, key: str, seed: str | None = None) -> str:
    """Return the hex SHA-256 of ``seed|purpose|key``, the rank of ``key`` under ``purpose``."""
    s = constants.seed() if seed is None else seed
    return hashlib.sha256((s + "|" + purpose + "|" + key).encode("utf-8")).hexdigest()


def h_int(purpose: str, key: str, seed: str | None = None) -> int:
    """Return ``h`` as an integer."""
    return int(h(purpose, key, seed), 16)


def ranked(keys: Iterable[str], purpose: str, seed: str | None = None) -> list[str]:
    """Return the keys sorted by ascending hash.

    Raises:
        ValueError: If a key repeats.
    """
    keys = list(keys)
    if len(set(keys)) != len(keys):
        raise ValueError("sampling keys must be unique")
    return sorted(keys, key=lambda k: (h(purpose, k, seed), k))


@dataclass
class Draw:
    """One hash-ranked draw: the primary keys and the reserve."""

    purpose: str
    pool_size: int
    primary: list[str] = field(default_factory=list)
    reserve: list[str] = field(default_factory=list)


def draw(
    keys: Iterable[str],
    purpose: str,
    n: int,
    n_reserve: int = 0,
    excluded: Collection[str] = (),
    seed: str | None = None,
) -> Draw:
    """Draw the first ``n`` non-excluded keys by hash rank and the next ``n_reserve`` as the reserve.

    Returns:
        The draw. A larger draw with the same purpose and exclusions starts with this one.

    Raises:
        ValueError: If the pool cannot fill the primary draw or the reserve.
    """
    order = ranked(keys, purpose, seed)
    excluded = set(excluded)
    d = Draw(purpose=purpose, pool_size=len(order))
    for k in order:
        if len(d.primary) == n and len(d.reserve) == n_reserve:
            break
        if k in excluded:
            continue
        if len(d.primary) < n:
            d.primary.append(k)
        else:
            d.reserve.append(k)
    if len(d.primary) < n:
        raise ValueError(f"{purpose}: pool has only {len(d.primary)} eligible keys, need {n}")
    if len(d.reserve) < n_reserve:
        raise ValueError(f"{purpose}: reserve has only {len(d.reserve)} keys, need {n_reserve}")
    return d


def pick_index(purpose: str, key: str, modulus: int, seed: str | None = None) -> int:
    """Return ``h_int(purpose, key) % modulus``."""
    return h_int(purpose, key, seed) % modulus


def submit_order(request_keys: Iterable[str], seed: str | None = None) -> list[str]:
    """Return request keys in the order a run sends them: ascending hash under the ``submit`` purpose."""
    # Hash order mixes judges, answer orders and pairs, so drift during a long run is spread evenly.
    return ranked(request_keys, constants.load()["judge_panel"]["purposes"]["submit"], seed)
