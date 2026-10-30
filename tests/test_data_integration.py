"""Checks on the pinned data (skipped when the downloads are absent). Seconds-long, CPU only."""

import gzip
import json

import pytest

from dpoaudit import battery, constants, frame, sampling

C = constants.load()
UF = constants.repo_path(C["inputs"]["uf_binarized"]["local"])
SEL = constants.repo_path(C["inputs"]["selector"]["local"])
RB2 = constants.repo_path(C["inputs"]["rb2"]["local"])
EXP01_MANIFEST = constants.repo_path("experiment_01_judge_panel/raw/panel_sample_manifest.json.gz")
needs_data = pytest.mark.skipif(not (UF.exists() and SEL.exists() and RB2.exists()), reason="pinned data not present")


@pytest.fixture(scope="module")
def fr():
    return frame.build_frame(frame.load_uf(UF), frame.load_selector(SEL))


@needs_data
def test_frame_matches_protocol(fr):
    assert len(fr.frame) == 60679 and fr.checks["strata"] == C["frame"]["strata_expected"]
    assert fr.checks["census_pairs"] == 42474
    assert fr.checks["missing_all_identical_text"] and fr.checks["string_order_equals_decimal_order"]
    assert len(frame.c_empty(fr.frame)) == 9 and len(frame.c_null_pool(fr.dedup)) == 423
    m = fr.checks["mean_lc_plus_lr"]
    assert round(m["E20"]) == 3933 and round(m["H20"]) == 2830


@needs_data
@pytest.mark.parametrize("stratum", ["H20_nontie", "E20_nontie"])
def test_uf_draw_reproduces_experiment1_sample(fr, stratum):
    """The calibration draw (no exclusions) equals Experiment 1's archived sample, item for item."""
    f = fr.frame
    keys = ["uf:" + p for p in f[f.stratum == stratum].prompt_id]
    d = sampling.draw(keys, C["purposes"]["uf_stratum"].format(stratum=stratum), 200, 200)
    rows = json.loads(gzip.decompress(EXP01_MANIFEST.read_bytes()))
    rows = [r for r in rows if r["set"] == "UF" and r["stratum"] == stratum]
    assert [r["item_key"] for r in rows if not r["reserve"]] == d.primary
    assert [r["item_key"] for r in rows if r["reserve"]] == d.reserve


@needs_data
def test_rb2_eligible_and_ties():
    rb2 = battery.load_rb2(RB2)
    el = battery.rb2_eligible(rb2)
    assert len(el.rows) == 1311 and sorted(el.dropped_shared_prompt.key) == ["rb2:Factuality:199", "rb2:Focus:1376"]
    ties = battery.rb2_ties_rows(rb2)
    pairs = [battery.rb2_tie_pair(r) for r in ties.itertuples(index=False)]
    assert len(pairs) == 51 and all(p["reference"] != p["other"] for p in pairs)
