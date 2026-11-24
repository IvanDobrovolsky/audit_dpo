"""Tests on the pinned data, skipped when the downloads are absent."""

import pytest
from conftest import needs_data

from audit_dpo import config, ultrafeedback


@pytest.fixture(scope="module")
def ranked():
    return ultrafeedback.load_ranked_pairs()


@needs_data
def test_pair_counts(ranked):
    pairs, checks = ranked
    assert len(pairs) == 60679 and pairs.in_h50.sum() == 30339 and (pairs.slice == config.E20).sum() == 12135
    assert {name: record["path"] for name, record in checks["inputs"].items()} == {
        name: config.INPUTS[name]["local"] for name in ("uf_binarized", "selector")
    }
    pair_checks = checks["pair_checks"]
    assert pair_checks["strata"] == config.PAIR_COUNTS["strata_expected"]
    assert pair_checks["missing_all_identical_text"] and pair_checks["string_order_equals_decimal_order"]
