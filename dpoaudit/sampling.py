"""Hash sampling without a random-number generator (protocol v1.2 §2.3, §5).

``h(purpose, key) = sha256((SEED + '|' + purpose + '|' + key).encode('utf-8')).hexdigest()``.
Items are ranked by ascending hex digest. The first ``n`` eligible items of a stratum form the
primary draw and the next ``n_reserve`` the reserve, so draws nest: any later, larger draw from the
same ranking contains the primary draw. Exclusions (S0 collisions) are applied while walking the ranking,
which keeps the draw deterministic and records what was skipped.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field

from . import constants


def h(purpose: str, key: str, seed: str | None = None) -> str:
    """Hex sha256 rank of ``key`` under ``purpose``."""
    s = constants.seed() if seed is None else seed
    return hashlib.sha256((s + "|" + purpose + "|" + key).encode("utf-8")).hexdigest()


def h_int(purpose: str, key: str, seed: str | None = None) -> int:
    return int(h(purpose, key, seed), 16)


def ranked(keys: Iterable[str], purpose: str, seed: str | None = None) -> list[str]:
    """Keys sorted by ascending hash (key as a tie-break that sha256 never needs in practice)."""
    keys = list(keys)
    if len(set(keys)) != len(keys):
        raise ValueError("sampling keys must be unique")
    return sorted(keys, key=lambda k: (h(purpose, k, seed), k))


@dataclass
class Draw:
    purpose: str
    pool_size: int
    primary: list[str] = field(default_factory=list)
    reserve: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # excluded keys met before the reserve was full

    def role(self) -> dict[str, tuple[str, int]]:
        """Key -> (role, position within role), positions starting at 0."""
        out = {k: ("primary", i) for i, k in enumerate(self.primary)}
        out.update({k: ("reserve", i) for i, k in enumerate(self.reserve)})
        return out


def draw(
    keys: Iterable[str],
    purpose: str,
    n: int,
    n_reserve: int = 0,
    excluded: Collection[str] = (),
    seed: str | None = None,
    allow_short_reserve: bool = False,
) -> Draw:
    """First ``n`` non-excluded keys by hash rank, then the next ``n_reserve``."""
    order = ranked(keys, purpose, seed)
    excluded = set(excluded)
    d = Draw(purpose=purpose, pool_size=len(order))
    for k in order:
        if len(d.primary) == n and len(d.reserve) == n_reserve:
            break
        if k in excluded:
            d.skipped.append(k)
        elif len(d.primary) < n:
            d.primary.append(k)
        else:
            d.reserve.append(k)
    if len(d.primary) < n:
        raise ValueError(f"{purpose}: pool has only {len(d.primary)} eligible keys, need {n}")
    if len(d.reserve) < n_reserve and not allow_short_reserve:
        raise ValueError(f"{purpose}: reserve has only {len(d.reserve)} keys, need {n_reserve}")
    return d


def pick_index(purpose: str, key: str, modulus: int, seed: str | None = None) -> int:
    """``int(h(purpose, key), 16) mod modulus`` (e.g. the RB2 rejected response, mod 3)."""
    return h_int(purpose, key, seed) % modulus


def bootstrap_index(b: int, i: int, n: int, seed: str | None = None) -> int:
    """Bootstrap draw i of replicate b: ``int(h('boot', f'{b}|{i}'), 16) mod n`` (protocol v1.2 §5)."""
    purpose = constants.load()["purposes"]["boot"]
    return h_int(purpose, f"{b}|{i}", seed) % n


def submit_order(request_keys: Iterable[str], seed: str | None = None) -> list[str]:
    """Submission order for Stage 2: ascending ``h('submit', request_key)``."""
    return ranked(request_keys, constants.load()["purposes"]["submit"], seed)
