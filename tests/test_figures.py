"""Tests of the figures: one verdict per judge from its two orders, the hardness shares, and byte-stable PDFs."""

import pandas as pd
import pytest

import audit_dpo.config
from audit_dpo.figures import hardness_map, length_signature, method_map, vote_matrix, votes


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
    assert votes.classes(votes.net(verdicts)).map(lambda name: votes.CLASSES[name][2]).tolist() == [
        "Confirmed",
        "lean to label",
        "lean to label",
        "lean to label",
        "lean against",
    ]


def test_the_hardness_shares_leave_out_pairs_with_a_missing_vote_and_sum_to_one_per_bin():
    pairs = pairs_with(v_claude_o1=["R", "R", "C", "X"], v_claude_o2=["R", "C", "C", "C"])
    pairs = pairs.assign(slice=["H50"] * 4, rank=[96, 97, 98, 99])
    shares = hardness_map.shares(pairs)["H50"]  # percentiles 96.5 and 97.5 share the 96% bin, 98.5 is in 98%
    assert shares.loc[96].tolist() == pytest.approx([0, 1, 0, 0, 0])  # nets -1 and -2 both lean to the label
    assert shares.loc[98].tolist() == pytest.approx([1, 0, 0, 0, 0]) and len(shares) == 2


def test_a_judge_s_agreement_counts_only_pairs_where_its_two_orders_agree():
    table = pd.DataFrame(
        {
            "majority": ["R", "R", "C", "C"],
            "claude": ["R", "S", "R", "C"],
            "gemini": ["X", "R", "C", "C"],
            "llama": ["S", "S", "S", "C"],
        }
    )
    assert vote_matrix.agreement(table) == {"claude": (2, 3), "gemini": (3, 3), "llama": (1, 1)}


def is_paper_pdf(data: bytes) -> bool:
    """Return whether the bytes are a PDF with no creation date and no Type 3 font, as conference checks want."""
    return data.startswith(b"%PDF") and b"/CreationDate" not in data and b"/Type3" not in data


def test_the_method_map_is_a_byte_stable_pdf():
    first = method_map.figure()
    assert first == method_map.figure() and is_paper_pdf(first)


@pytest.mark.parametrize("module", [hardness_map, length_signature, vote_matrix])
def test_the_panel_figures_are_byte_stable_pdfs(module):
    if not all(audit_dpo.config.INPUTS[name].path.exists() for name in ("panel_pairs", "panel_audit")):
        pytest.skip("the panel's tables are not downloaded (make data)")
    first = module.figure()
    assert first == module.figure() and is_paper_pdf(first)
