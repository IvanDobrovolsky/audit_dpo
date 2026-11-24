"""Content hashes of JSON rows that do not depend on file encoding (hash spec v1)."""

from __future__ import annotations

import datetime as _dt
import decimal
import gzip
import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

# Stored next to every digest; change it whenever the canonical form changes.
HASH_SPEC = "hash-spec-v1"

type JSON = dict[str, JSON] | list[JSON] | str | int | float | bool | None
type RowValue = JSON | tuple[RowValue, ...] | decimal.Decimal | _dt.date | _dt.time | np.generic


def _canon_value(v: RowValue) -> JSON:
    if isinstance(v, np.generic):
        v = v.item()  # np.float64 is a float whose repr is 'np.float64(...)'
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        # JSONL floats arrive as source text (parse_float=str); other floats use repr, which round-trips exactly.
        return repr(v)
    if isinstance(v, decimal.Decimal):
        return str(v)
    if isinstance(v, dict):
        return {str(k): _canon_value(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_canon_value(x) for x in v]
    if isinstance(v, (_dt.datetime, _dt.date, _dt.time)):
        return v.isoformat()
    raise TypeError(f"hash-spec-v1: unsupported value type {type(v).__name__}")


def canonical_json(obj: JSON) -> str:
    """Return canonical JSON text (sorted keys, compact, no NaN) for an already canonical object."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def canonical_bytes(obj: RowValue) -> bytes:
    """Return the canonical UTF-8 bytes of a value, with non-integer numbers written as strings."""
    # 'surrogatepass' keeps lone surrogates from escaped JSON (\\ud800) deterministic instead of crashing.
    return canonical_json(_canon_value(obj)).encode("utf-8", "surrogatepass")


def _reject_constant(s: str) -> str:
    raise ValueError(f"hash-spec-v1: non-finite JSON constant {s!r} in source")


def load_jsonl_line(line: str | bytes) -> JSON:
    """Parse one JSONL row, keeping non-integer numbers as their exact source text.

    Raises:
        ValueError: If the row holds NaN or Infinity.
    """
    return json.loads(line, parse_float=str, parse_constant=_reject_constant)


class RowHasher:
    """Accumulate an order-sensitive and an order-invariant digest of a table's rows."""

    def __init__(self) -> None:
        self._seq = hashlib.sha256()
        self._row_hashes: list[str] = []
        self.n_rows = 0
        self.n_surrogate_rows = 0

    def add(self, row: RowValue) -> str:
        """Add one row and return its SHA-256 hex digest."""
        b = canonical_bytes(row) + b"\n"
        try:
            b.decode("utf-8")
        except UnicodeDecodeError:
            self.n_surrogate_rows += 1
        self._seq.update(b)
        h = hashlib.sha256(b).hexdigest()
        self._row_hashes.append(h)
        self.n_rows += 1
        return h

    def result(self) -> dict[str, str | int]:
        """Return the row count, ``rows_sha256`` (order-sensitive) and ``rows_multiset_sha256`` (order-invariant)."""
        ms = hashlib.sha256("".join(h + "\n" for h in sorted(self._row_hashes)).encode("ascii")).hexdigest()
        return {
            "hash_spec": HASH_SPEC,
            "n_rows": self.n_rows,
            "rows_sha256": self._seq.hexdigest(),
            "rows_multiset_sha256": ms,
            "n_rows_with_lone_surrogates": self.n_surrogate_rows,
        }


def hash_rows(rows: Iterable[RowValue]) -> dict[str, str | int]:
    """Return ``RowHasher.result()`` for the given rows."""
    h = RowHasher()
    for r in rows:
        h.add(r)
    return h.result()


def iter_jsonl(path: str | Path) -> Iterator[JSON]:
    """Yield the rows of a .jsonl or .jsonl.gz file, skipping blank lines."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rb") as f:
        for raw in f:
            if raw.strip():
                yield load_jsonl_line(raw)


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def git_blob_sha1(path: str | Path) -> str:
    """Return a file's git blob id, as ``git hash-object`` prints it."""
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
