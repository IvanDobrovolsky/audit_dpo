import hashlib

import pytest

from audit_dpo import constants, sampling

KEYS = [f"uf:{i:04d}" for i in range(500)]


def test_hash_is_sha256_of_seed_purpose_and_key():
    seed = "dpo-margin-audit|phase0|v1"
    assert seed == constants.SEED
    exp = hashlib.sha256((seed + "|" + "uf-H20_nontie" + "|" + "uf:abc").encode("utf-8")).hexdigest()
    assert sampling.hash_hex("uf-H20_nontie", "uf:abc") == exp
    assert sampling.hash_int("uf-H20_nontie", "uf:abc") == int(exp, 16)
    a = sampling.hash_hex("p", "k")
    assert a != sampling.hash_hex("p", "k2") and a != sampling.hash_hex("p2", "k")
    assert a != sampling.hash_hex("p", "k", seed="other")


def test_draw_is_ascending_hash_rank_and_input_order_free():
    d1 = sampling.draw(KEYS, "p", 20)
    assert d1 == sampling.draw(list(reversed(KEYS)), "p", 20)
    assert sampling.draw(KEYS, "p", 10) == d1[:10]  # a larger draw starts with a smaller one
    hs = [sampling.hash_hex("p", k) for k in d1]
    assert hs == sorted(hs)
    assert max(hs) < min(sampling.hash_hex("p", k) for k in set(KEYS) - set(d1))


def test_draw_refuses_a_small_pool_and_repeated_keys():
    with pytest.raises(ValueError, match="pool has only 500 keys, need 501"):
        sampling.draw(KEYS, "p", 501)
    with pytest.raises(ValueError, match="unique"):
        sampling.draw([*KEYS, KEYS[0]], "p", 1)
