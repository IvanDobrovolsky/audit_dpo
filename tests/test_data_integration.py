"""Tests on the pinned data, skipped when the downloads are absent."""

from conftest import needs_data

from audit_dpo import config

COLUMNS = ["uf_row", "prompt_id", "instruction", "chosen_text", "rejected_text", "score_chosen", "score_rejected"]
COLUMNS += ["lc", "lr", "learning_order", "rank", "in_h50", "slice", "tie"]


@needs_data
def test_ranked_pairs(ranked):
    assert list(ranked.columns) == COLUMNS and len(ranked) == config.N_PAIRS == 60679
    assert ranked.slice.value_counts().to_dict() == {config.H50: 30339, config.MID: 18205, config.E20: 12135}
    assert ranked.groupby("slice").tie.sum().to_dict() == {config.E20: 771, config.H50: 5051, config.MID: 1468}
    assert ranked.in_h50.sum() == 30339 and ranked.prompt_id.is_unique
