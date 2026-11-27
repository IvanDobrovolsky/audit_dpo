"""Tests of length_vs_hardness.py: the HelpSteer3 lines it reads."""

import gzip
import json

import pandas as pd
import pydantic
import pytest
from conftest import REV

from audit_dpo import config
from experiment_03_length_vs_hardness import length_vs_hardness

LINE = {"domain": "code", "response1": "a", "response2": "bb", "overall_preference": -2, "language": "en"}


def test_a_helpsteer3_line_keeps_the_fields_the_report_reads():
    pair = length_vs_hardness.HelpSteer3Pair.model_validate(LINE)
    assert pair.model_dump() == {"domain": "code", "response1": "a", "response2": "bb", "overall_preference": -2}


@pytest.mark.parametrize(
    "change",
    [{"overall_preference": 2.5}, {"overall_preference": 4}, {"domain": "law"}, {"response1": ["a"]}],
)
def test_a_helpsteer3_line_of_the_wrong_shape_is_refused(change):
    with pytest.raises(pydantic.ValidationError):
        length_vs_hardness.HelpSteer3Pair.model_validate(LINE | change)


def test_every_score_gap_falls_in_one_bin_even_off_the_half_point_grid():
    gaps = [0, 0.5, 1, 1.3, 1.5, 2, 2.5, 3, 4.3, 5, 5.8, 8.5]
    pairs = pd.DataFrame(
        {
            "score_chosen": [9.0 for _ in gaps],
            "score_rejected": [9.0 - gap for gap in gaps],
            "total": 10,
            "chosen_longer": 1.0,
            "regime": "chat",
            "pct_Qwen2.5-7B": 50.0,
        }
    )
    n = {row["gap"]: row["n"] for row in length_vs_hardness.uf_label_hardness(pairs)}
    assert n == {"tie (0)": 1, "0.5": 1, "1": 1, "1.5": 2, "2": 1, "2.5-3": 2, "3.5-5": 2, "> 5": 2}


def test_helpsteer3_is_read_as_utf8_so_lengths_count_characters(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    pin = config.Pin(repo="nvidia/HelpSteer3", revision=REV, file="train.jsonl.gz")
    monkeypatch.setattr(config, "INPUTS", {"hs3_train": pin})
    pin.path.parent.mkdir(parents=True)
    # 7 characters but 14 UTF-8 bytes, against 10; a cp1252 read fails on the byte 0x81
    line = LINE | {
        "domain": "multilingual",
        "response1": "спасибо",
        "response2": "thank you!",
        "overall_preference": -1,
    }
    pin.path.write_bytes(gzip.compress(json.dumps(line, ensure_ascii=False).encode("utf-8") + b"\n"))
    strength1 = length_vs_hardness.hs3()["by_strength"][1]
    assert strength1["median_total"] == 17 and strength1["longer_preferred_multilingual"] == 0.0
