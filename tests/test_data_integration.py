"""Tests on the pinned data, skipped when the downloads are absent."""

import gzip
import json

import pytest

from audit_dpo import constants, frame, sampling

C = constants.load()
UF = constants.repo_path(C["inputs"]["uf_binarized"]["local"])
SEL = constants.repo_path(C["inputs"]["selector"]["local"])
EXP01_MANIFEST = constants.repo_path("experiment_01_judge_panel/raw/panel_sample_manifest.json.gz")
needs_data = pytest.mark.skipif(not (UF.exists() and SEL.exists()), reason="pinned data not present")


@pytest.fixture(scope="module")
def fr():
    return frame.build_frame(frame.load_uf(UF), frame.load_selector(SEL))


@needs_data
def test_frame_matches_protocol(fr):
    f = fr.frame
    assert len(f) == 60679 and f.in_h50.sum() == 30339 and (f.slice == "E20").sum() == 12135
    assert fr.checks["strata"] == C["frame"]["strata_expected"]
    assert fr.checks["h50_strata"] == {"H50_nontie": 25288, "H50_tie": 5051}
    assert fr.checks["missing_all_identical_text"] and fr.checks["string_order_equals_decimal_order"]


@needs_data
def test_uf_draw_reproduces_experiment1_sample(fr):
    f = fr.frame
    rows = json.loads(gzip.decompress(EXP01_MANIFEST.read_bytes()))
    for stratum in ("H20_nontie", "E20_nontie"):
        keys = ["uf:" + p for p in f[f.stratum == stratum].prompt_id]
        d = sampling.draw(keys, f"uf-{stratum}", 200, 200)  # the purpose run_panel.py used
        archived = [r for r in rows if r["set"] == "UF" and r["stratum"] == stratum]
        assert [r["item_key"] for r in archived if not r["reserve"]] == d.primary
        assert [r["item_key"] for r in archived if r["reserve"]] == d.reserve
