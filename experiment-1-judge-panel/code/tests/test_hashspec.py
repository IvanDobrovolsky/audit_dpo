import gzip
import json

import pytest

from dpoaudit.hashspec import canonical_bytes, hash_rows, iter_jsonl, load_jsonl_line

ROWS = [
    {"b": 1, "a": "é", "s": 7.50},
    {"a": "x", "b": [1, 2.0, {"z": None, "y": True}]},
    {"a": "日本", "b": -0.0},
]


def test_canonical_form_sorted_compact_utf8():
    assert canonical_bytes({"b": 1, "a": "é"}) == '{"a":"é","b":1}'.encode()


def test_jsonl_keeps_number_source_text():
    row = load_jsonl_line('{"x": 7.50, "y": 1e3, "z": 3}')
    assert row == {"x": "7.50", "y": "1e3", "z": 3}


def test_parquet_style_float_uses_repr():
    assert canonical_bytes({"x": 0.1}) == b'{"x":"0.1"}'


def test_multiset_hash_is_order_invariant_and_sequence_hash_is_not():
    a, b = hash_rows(ROWS), hash_rows(list(reversed(ROWS)))
    assert a["rows_multiset_sha256"] == b["rows_multiset_sha256"]
    assert a["rows_sha256"] != b["rows_sha256"]


def test_key_order_and_whitespace_do_not_matter(tmp_path):
    p1, p2 = tmp_path / "a.jsonl", tmp_path / "b.jsonl.gz"
    p1.write_text('{"a": 1, "b": 2.50}\n\n{"c": "x"}\n', encoding="utf-8")
    with gzip.open(p2, "wt", encoding="utf-8") as f:
        f.write('{"b":2.50,"a":1}\r\n{"c":"x"}\r\n')
    assert hash_rows(iter_jsonl(p1)) == hash_rows(iter_jsonl(p2))


def test_number_text_change_changes_hash(tmp_path):
    assert hash_rows([load_jsonl_line('{"x": 2.5}')]) != hash_rows([load_jsonl_line('{"x": 2.50}')])


def test_non_finite_rejected():
    with pytest.raises(ValueError):
        load_jsonl_line('{"x": NaN}')
    with pytest.raises(ValueError):
        json.dumps(float("nan"), allow_nan=False)
