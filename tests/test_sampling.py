import hashlib

from audit_dpo import constants, sampling

KEYS = [f"uf:{i:04d}" for i in range(500)]


def test_hash_is_sha256_of_seed_purpose_and_key():
    seed = "dpo-margin-audit|phase0|v1"
    assert constants.seed() == seed
    exp = hashlib.sha256((seed + "|" + "uf-H20_nontie" + "|" + "uf:abc").encode("utf-8")).hexdigest()
    assert sampling.h("uf-H20_nontie", "uf:abc") == exp
    a = sampling.h("p", "k")
    assert a != sampling.h("p", "k2") and a != sampling.h("p2", "k") and a != sampling.h("p", "k", seed="other")


def test_draw_is_ascending_hash_rank_and_input_order_free():
    d1 = sampling.draw(KEYS, "p", 10, 10)
    d2 = sampling.draw(list(reversed(KEYS)), "p", 10, 10)
    assert d1.primary == d2.primary and d1.reserve == d2.reserve
    hs = [sampling.h("p", k) for k in d1.primary + d1.reserve]
    assert hs == sorted(hs)
    assert max(hs) < min(sampling.h("p", k) for k in set(KEYS) - set(d1.primary + d1.reserve))
