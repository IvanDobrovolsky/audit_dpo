import gzip

import numpy as np
import pytest

from audit_dpo.hashspec import canonical_bytes, hash_rows, iter_jsonl, load_jsonl_line

ROWS = [
    {"b": 1, "a": "é", "s": 7.50},
    {"a": "x", "b": [1, 2.0, {"z": None, "y": True}]},
    {"a": "日本", "b": -0.0},
]


def test_row_hashes_are_canonical(tmp_path):
    assert canonical_bytes({"b": 1, "a": "é"}) == '{"a":"é","b":1}'.encode()
    assert load_jsonl_line('{"x": 7.50, "y": 1e3, "z": 3}') == {"x": "7.50", "y": "1e3", "z": 3}
    assert hash_rows([load_jsonl_line('{"x": 2.5}')]) != hash_rows([load_jsonl_line('{"x": 2.50}')])
    with pytest.raises(ValueError):
        load_jsonl_line('{"x": NaN}')
    p1, p2 = tmp_path / "a.jsonl", tmp_path / "b.jsonl.gz"
    p1.write_text('{"a": 1, "b": 2.50}\n\n{"c": "x"}\n', encoding="utf-8")
    with gzip.open(p2, "wt", encoding="utf-8") as f:
        f.write('{"b":2.50,"a":1}\r\n{"c":"x"}\r\n')
    assert hash_rows(iter_jsonl(p1)) == hash_rows(iter_jsonl(p2))
    a, b = hash_rows(ROWS), hash_rows(list(reversed(ROWS)))
    assert a["rows_multiset_sha256"] == b["rows_multiset_sha256"] and a["rows_sha256"] != b["rows_sha256"]


def test_numpy_scalars_hash_like_python_values():
    row = {"x": np.float64(0.1), "n": np.int64(3), "b": np.bool_(True)}
    assert canonical_bytes(row) == canonical_bytes({"x": 0.1, "n": 3, "b": True}) == b'{"b":true,"n":3,"x":"0.1"}'
