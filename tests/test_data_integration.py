"""Tests on the pinned data, skipped when the downloads are absent."""

import pytest

from audit_dpo import constants, frame

C = constants.load()
UF = constants.repo_path(C["inputs"]["uf_binarized"]["local"])
SEL = constants.repo_path(C["inputs"]["selector"]["local"])
needs_data = pytest.mark.skipif(not (UF.exists() and SEL.exists()), reason="pinned data not present")


@pytest.fixture(scope="module")
def fr():
    return frame.build_frame(frame.load_uf(UF), frame.load_selector(SEL))


@needs_data
def test_frame_counts(fr):
    f = fr.frame
    assert len(f) == 60679 and f.in_h50.sum() == 30339 and (f.slice == "E20").sum() == 12135
    assert fr.checks["strata"] == C["frame"]["strata_expected"]
    assert fr.checks["missing_all_identical_text"] and fr.checks["string_order_equals_decimal_order"]
