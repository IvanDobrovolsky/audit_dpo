import hashlib

import pytest

from dpoaudit import constants, sampling

KEYS = [f"uf:{i:04d}" for i in range(500)]


def test_hash_formula_matches_protocol():
    seed = "dpo-margin-audit|phase0|v1"
    assert constants.seed() == seed
    exp = hashlib.sha256((seed + "|" + "uf-H20_nontie" + "|" + "uf:abc").encode("utf-8")).hexdigest()
    assert sampling.h("uf-H20_nontie", "uf:abc") == exp


def test_hash_depends_on_seed_purpose_and_key():
    a = sampling.h("p", "k")
    assert a != sampling.h("p", "k2") and a != sampling.h("p2", "k") and a != sampling.h("p", "k", seed="other")


def test_draw_is_ascending_hash_rank_and_input_order_free():
    d1 = sampling.draw(KEYS, "p", 10, 10)
    d2 = sampling.draw(list(reversed(KEYS)), "p", 10, 10)
    assert d1.primary == d2.primary and d1.reserve == d2.reserve
    hs = [sampling.h("p", k) for k in d1.primary + d1.reserve]
    assert hs == sorted(hs)
    assert max(hs) < min(sampling.h("p", k) for k in set(KEYS) - set(d1.primary + d1.reserve))


def test_draws_nest():
    small, big = sampling.draw(KEYS, "p", 10, 10), sampling.draw(KEYS, "p", 40, 0)
    assert big.primary[:10] == small.primary and big.primary[10:20] == small.reserve


def test_exclusions_are_skipped_and_recorded():
    base = sampling.draw(KEYS, "p", 5, 5)
    excl = {base.primary[1], base.reserve[0]}
    d = sampling.draw(KEYS, "p", 5, 5, excluded=excl)
    assert set(d.skipped) == excl
    assert not excl & set(d.primary + d.reserve)
    assert d.primary == [k for k in base.primary + base.reserve if k not in excl][:5]


def test_short_pool_and_short_reserve():
    with pytest.raises(ValueError):
        sampling.draw(KEYS[:3], "p", 5)
    with pytest.raises(ValueError):
        sampling.draw(KEYS[:7], "p", 5, 5)
    d = sampling.draw(KEYS[:7], "p", 5, 5, allow_short_reserve=True)
    assert len(d.primary) == 5 and len(d.reserve) == 2


def test_duplicate_keys_rejected():
    with pytest.raises(ValueError):
        sampling.draw(["a", "a", "b"], "p", 1)


def test_pick_index_and_bootstrap_index():
    j = sampling.pick_index("rb2-rej", "rb2:Focus:1", 3)
    assert j == int(sampling.h("rb2-rej", "rb2:Focus:1"), 16) % 3
    idx = [sampling.bootstrap_index(0, i, 200) for i in range(200)]
    assert all(0 <= x < 200 for x in idx)
    assert idx[7] == int(sampling.h("boot", "0|7"), 16) % 200
    assert idx == [sampling.bootstrap_index(0, i, 200) for i in range(200)]


def test_submit_order_is_hash_ranked():
    ks = [f"{i:064x}" for i in range(20)]
    order = sampling.submit_order(ks)
    assert sorted(order) == sorted(ks)
    assert [sampling.h("submit", k) for k in order] == sorted(sampling.h("submit", k) for k in ks)
