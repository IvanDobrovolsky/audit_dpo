"""Tests on the pinned data, skipped when the downloads are absent."""

from conftest import needs_data

from audit_dpo import config


@needs_data
def test_pair_counts(ranked):
    assert len(ranked) == 60679 and ranked.in_h50.sum() == 30339 and (ranked.slice == config.E20).sum() == 12135
