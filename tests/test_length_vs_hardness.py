"""Tests of length_vs_hardness.py: the HelpSteer3 lines it reads."""

import pydantic
import pytest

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
