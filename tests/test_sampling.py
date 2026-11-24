"""Tests of audit_dpo/sampling.py: the hash and the draw."""

import hashlib

import pytest

from audit_dpo import sampling

KEYS = [f"uf:{i:04d}" for i in range(500)]


def test_hash_is_sha256_of_seed_purpose_and_key():
    expected = hashlib.sha256(b"dpo-margin-audit|phase0|v1|uf-H20_nontie|uf:abc").hexdigest()
    assert sampling.hash_hex("uf-H20_nontie", "uf:abc") == expected
    assert sampling.hash_int("uf-H20_nontie", "uf:abc") == int(expected, 16)
    assert sampling.hash_hex("p", "k") not in {sampling.hash_hex("p", "k2"), sampling.hash_hex("p2", "k")}


def test_draw_is_ascending_hash_rank_and_input_order_free():
    drawn = sampling.draw(KEYS, "p", 20)
    assert drawn == sampling.draw(list(reversed(KEYS)), "p", 20)
    assert sampling.draw(KEYS, "p", 10) == drawn[:10]  # a larger draw starts with a smaller one
    hashes = [sampling.hash_hex("p", k) for k in drawn]
    assert hashes == sorted(hashes)
    assert max(hashes) < min(sampling.hash_hex("p", k) for k in set(KEYS) - set(drawn))
    assert sampling.draw(KEYS, "q", 20) != drawn  # another purpose is another draw


def test_draw_refuses_a_small_pool():
    with pytest.raises(ValueError, match="p: pool has only 500 keys, need 501"):
        sampling.draw(KEYS, "p", 501)
