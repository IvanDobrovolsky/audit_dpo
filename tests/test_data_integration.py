"""Tests on the pinned data, skipped when the downloads are absent."""

import pytest

from audit_dpo import constants, ultrafeedback

UF = constants.repo_path(constants.INPUTS["uf_binarized"]["local"])
SEL = constants.repo_path(constants.INPUTS["selector"]["local"])
needs_data = pytest.mark.skipif(not (UF.exists() and SEL.exists()), reason="pinned data not present")


@pytest.fixture(scope="module")
def ranked():
    return ultrafeedback.load_ranked_pairs()


@needs_data
def test_pair_counts(ranked):
    pairs, checks = ranked
    assert len(pairs) == 60679 and pairs.in_h50.sum() == 30339 and (pairs.slice == "E20").sum() == 12135
    assert (
        checks["inputs"]["uf_binarized"]["matches_pin"]
        and checks["selector"]["sha256"] == constants.INPUTS["selector"]["sha256"]
    )
    pair_checks = checks["pair_checks"]
    assert pair_checks["strata"] == constants.PAIR_COUNTS["strata_expected"]
    assert pair_checks["missing_all_identical_text"] and pair_checks["string_order_equals_decimal_order"]
