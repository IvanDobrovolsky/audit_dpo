"""Hash spec v1 (protocol v1.2 §5): content hashes that do not depend on file encoding.

Rules implemented here:
- Canonical JSON: ``json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)``,
  UTF-8, one row per line, LF line endings.
- Numbers: integers stay JSON integers; non-integer numbers are written as JSON *strings*
  holding the original source text. JSONL sources keep their exact source text
  (``parse_float=str``). Parquet has no source text, so a float is written as Python's
  shortest round-trip ``repr`` (deterministic across platforms).
- Never hash parquet bytes (they embed writer library versions); hash row content instead.
- gzip: hash the decompressed content, never the compressed bytes.

Two digests per table:
- ``rows_sha256``: sha256 of the canonical rows in source order (detects reordering).
- ``rows_multiset_sha256``: sha256 of the sorted per-row sha256 hex lines, one per line with LF
  (order-invariant; the "shuffle the rows, hash unchanged" test).
"""

from __future__ import annotations

import datetime as _dt
import decimal
import gzip
import hashlib
import json
import math
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

HASH_SPEC = "hash-spec-v1"


def _canon_value(v: Any) -> Any:
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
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


def canonical_json(obj: Any) -> str:
    """Canonical JSON text for an already-canonicalised object (floats must be strings)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def canonical_bytes(obj: Any) -> bytes:
    # 'surrogatepass' keeps lone surrogates from escaped JSON (\\ud800) deterministic instead of crashing.
    return canonical_json(_canon_value(obj)).encode("utf-8", "surrogatepass")


def _reject_constant(s: str) -> str:
    raise ValueError(f"hash-spec-v1: non-finite JSON constant {s!r} in source")


def load_jsonl_line(line: str | bytes) -> Any:
    """Parse one JSONL row keeping non-integer numbers as their exact source text."""
    return json.loads(line, parse_float=str, parse_constant=_reject_constant)


class RowHasher:
    def __init__(self) -> None:
        self._seq = hashlib.sha256()
        self._row_hashes: list[str] = []
        self.n_rows = 0
        self.n_surrogate_rows = 0

    def add(self, row: Any) -> str:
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

    def result(self) -> dict[str, Any]:
        ms = hashlib.sha256("".join(h + "\n" for h in sorted(self._row_hashes)).encode("ascii")).hexdigest()
        return {
            "hash_spec": HASH_SPEC,
            "n_rows": self.n_rows,
            "rows_sha256": self._seq.hexdigest(),
            "rows_multiset_sha256": ms,
            "n_rows_with_lone_surrogates": self.n_surrogate_rows,
        }


def hash_rows(rows: Iterable[Any]) -> dict[str, Any]:
    h = RowHasher()
    for r in rows:
        h.add(r)
    return h.result()


def iter_jsonl(path: str | Path) -> Iterator[Any]:
    """Rows of a .jsonl or .jsonl.gz file; blank lines are skipped."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rb") as f:
        for raw in f:
            if raw.strip():
                yield load_jsonl_line(raw)


def iter_parquet(path: str | Path, columns: list[str] | None = None, batch_size: int = 2048) -> Iterator[dict]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        yield from batch.to_pylist()


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def decompressed_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def git_blob_sha1(path: str | Path) -> str:
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def is_finite_float_text(s: str) -> bool:
    try:
        return math.isfinite(float(s))
    except ValueError:
        return False
