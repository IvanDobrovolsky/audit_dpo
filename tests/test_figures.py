"""Tests of the figures: one verdict per judge from its two orders, the difficulty shares, and byte-stable PDFs."""

import pandas as pd
import pytest

import audit_dpo.config
from audit_dpo.figures import audit, difficulty_map, eval_table, length, rank_agreement, votes


def pairs_with(**columns: list[str]) -> pd.DataFrame:
    """Return pairs with the six vote columns, every judge C in both orders unless given."""
    n = len(next(iter(columns.values())))
    names = [f"v_{judge}_{order}" for judge in ("claude", "gemini", "llama") for order in ("o1", "o2")]
    return pd.DataFrame({name: columns.get(name, ["C"] * n) for name in names})


def test_a_judge_s_two_orders_become_one_verdict_and_a_split_counts_half():
    pairs = pairs_with(
        v_claude_o1=["C", "R", "C", "X", "R"],
        v_claude_o2=["C", "R", "R", "C", "R"],
        v_gemini_o1=["C", "C", "C", "C", "R"],
        v_gemini_o2=["C", "C", "C", "C", "R"],
        v_llama_o1=["C", "C", "C", "C", "R"],
        v_llama_o2=["C", "C", "C", "C", "C"],
    )
    verdicts = votes.judge_verdicts(pairs)
    assert verdicts.claude.tolist() == ["C", "R", "S", "X", "R"]
    assert votes.net(verdicts).tolist() == [-3, -1, -2, -2, 2]  # a split or a missing order counts 0
    assert votes.classes(votes.net(verdicts)).tolist() == [
        "Confirmed",
        "Lean confirm",
        "Lean confirm",
        "Lean confirm",
        "Lean reverse",
    ]


def test_the_difficulty_shares_leave_out_pairs_with_a_missing_vote_and_sum_to_one_per_bin():
    pairs = pairs_with(v_claude_o1=["R", "R", "C", "X"], v_claude_o2=["R", "C", "C", "C"])
    pairs = pairs.assign(slice=["H50"] * 4, rank=[96, 97, 98, 99])
    shares = difficulty_map.shares(pairs)["H50"]  # percentiles 96.5 and 97.5 share the 96% bin, 98.5 is in 98%
    assert shares.loc[96].tolist() == pytest.approx([0, 1, 0, 0, 0])  # nets -1 and -2 both lean to the label
    assert shares.loc[98].tolist() == pytest.approx([1, 0, 0, 0, 0]) and len(shares) == 2


def is_paper_pdf(data: bytes) -> bool:
    """Return whether the bytes are a PDF with no creation date, no Type 3 font and no raster image.

    Conference checks reject Type 3 fonts; a raster image's bytes differ between systems, so reproduce would fail.
    """
    return data.startswith(b"%PDF") and not any(
        mark in data for mark in (b"/CreationDate", b"/Type3", b"/Subtype /Image")
    )


def test_each_run_s_gap_is_its_score_minus_full_dpo_s_for_the_same_judge():
    runs = pd.DataFrame(
        {
            "arm": ["full_dpo", "audit_dpo"] * 2,
            "judge": ["gpt-4o"] * 2 + ["deepseek-v3.1"] * 2,
            "ae_lc_win_rate": [10.0, 12.5, 8.0, 7.0],
            "mt_average": [6.0, 6.5, 5.0, 5.25],
        }
    )
    values, gap = eval_table.gaps(runs)
    assert gap.loc["audit_dpo", ("ae_lc_win_rate", "gpt-4o")] == 2.5
    assert gap.loc["audit_dpo", ("mt_average", "deepseek-v3.1")] == 0.25
    assert values.index.tolist()[:3] == ["sft", "full_dpo", "selective_dpo"]  # the runs in the paper's order


def test_the_audit_panel_reads_each_estimate_with_its_interval():
    report = {
        "precision": {"precision": {"p": 0.76, "lo": 0.6, "hi": 0.9}, "length_rule_agrees_with_majority": {"p": 0.5}},
        "estimates": {"all_h50": {key: {"theta": 0.4, "lo": 0.3, "hi": 0.5} for key in ("l_1", "l_star", "l_0")}},
    }
    rows = {label: value for _, label, value, _ in audit.estimates(report)}
    assert rows["Precision of the flips"] is None and rows["Authors agree"]["p"] == 0.76  # a header, then its rows
    assert rows["Active PPI (l = 1)"] == {"p": 0.4, "lo": 0.3, "hi": 0.5}  # active PPI's theta, under p


def test_the_benchmark_figure_is_one_byte_stable_pdf():
    first = eval_table.figures()
    assert list(first) == [eval_table.OUT] and all(is_paper_pdf(data) for data in first.values())
    assert first == eval_table.figures()


@pytest.mark.parametrize("module", [difficulty_map, length, audit, rank_agreement])
def test_the_panel_figures_are_byte_stable_pdfs(module):
    if not all(audit_dpo.config.INPUTS[name].path.exists() for name in ("panel_pairs", "panel_audit")):
        pytest.skip("the panel's tables are not downloaded (make data)")
    first = module.figures()
    assert first == module.figures() and all(is_paper_pdf(data) for data in first.values())
