"""Tests of the docs' result tables: drawn from the results in config order, only the text between markers changed."""

import numpy as np
import pandas as pd
import pytest

import audit_dpo.config
import audit_dpo.eval.config
from audit_dpo import reproduce
from audit_dpo.figures import docs_tables, eval_table

DS = "deepseek-v4.1-flash"
MAIN = audit_dpo.eval.config.MAIN_JUDGE
RETIRED = audit_dpo.eval.config.RETIRED[0]
CIS = ["ci90_low", "ci90_high", "ci95_low", "ci95_high"]
DOC = """# Notes

Prose with | a pipe |, an <!-- other comment --> and a block's syntax: `<!-- results: <table> -->`.

<!-- results: readings model=qwen3-1.7b seed=42 -->
stale text a hand edit left here
<!-- end results -->
Text right after a block.

<!-- results: benchmarks model=qwen3-1.7b seed=42 -->

| an old | table |
|---|---|

<!-- end results -->

<!-- results: direction model=qwen3-1.7b seed=42 -->
<!-- end results -->

The end.
"""


def direction_rows() -> pd.DataFrame:
    """Return a small direction table: DeepSeek's row first, a pair out of order, Arena-Hard in one row, two seeds."""
    table = pd.DataFrame(
        {
            "judge": [DS, MAIN, MAIN],
            "arm": ["audit_dpo", "confirmedflipped_dpo", "audit_dpo"],
            "baseline": ["full_dpo", "audit_dpo", "full_dpo"],
            "lc": [0.651264, 0.491272, 2.382627],
            "lc_ci95_low": [-0.612318, -1.610552, 0.494586],
            "lc_ci95_high": [2.04555, 2.566917, 4.255358],
            "mt": [0.0875, -0.075, 0.13125],
            "mt_ci95_low": [-0.2125, -0.35, -0.16875],
            "mt_ci95_high": [0.381406, 0.20625, 0.43125],
            "ah": [np.nan, -1.5, np.nan],
            "ah_ci95_low": [np.nan, -3.25, np.nan],
            "ah_ci95_high": [np.nan, 0.5, np.nan],
            "lc_as_mt": ["same", "opposite", "same"],
            "ah_as_lc": ["not run", "opposite", "not run"],
            "ah_as_mt": ["not run", "same", "not run"],
        }
    ).assign(model="qwen3-1.7b", seed=42, complete=True)
    retired = table.iloc[[2]].assign(judge=RETIRED, lc=5.0)  # shown nowhere
    return pd.concat([table, retired, table.assign(seed=43, lc=9.0)])


def results() -> dict[str, pd.DataFrame]:
    """Return small results tables: two judges, the second first, a retired one, a post-hoc run only the main one judged,
    and two seeds."""
    scores = [("audit_dpo", MAIN, 18.651703, 6.825), ("full_dpo", DS, 13.032382, 6.35625)]
    scores += [("full_dpo", MAIN, 16.269076, 6.925), ("confirmed_dpo", MAIN, 21.923474, 6.95625)]
    scores += [("audit_dpo", DS, 15.0, 6.44375), ("full_dpo", RETIRED, 30.0, 7.5)]  # the retired judge's: shown nowhere
    runs = pd.DataFrame(scores, columns=["arm", "judge", "ae_lc_win_rate", "mt_average"])
    runs["ah_win_rate"] = runs.arm.map({"full_dpo": 7.7, "audit_dpo": 8.01}).where(runs.judge == DS)  # DeepSeek only
    runs = runs.assign(model="qwen3-1.7b", seed=42, complete=True)
    others = [runs.assign(model="qwen3-0.6b", ae_lc_win_rate=1.0), runs.assign(seed=43, ae_lc_win_rate=2.0)]
    lc = [("confirmedflipped_dpo", "confirmed_dpo", -2.7805, -4.2501, -1.375865, -4.585207, -1.121695)]
    lc += [("confirmed_dpo", "selective_dpo", 1.504709, -0.286207, 3.236507, -0.624542, 3.598537)]
    differences = pd.DataFrame(lc, columns=["arm", "baseline", "difference", *CIS]).assign(statistic="ae_lc_win_rate")
    differences = pd.concat([differences.assign(judge=DS, difference=9.0), differences.assign(judge=MAIN)])
    differences = pd.concat([differences, differences.assign(statistic="mt_average", difference=0.5)])
    differences = differences.assign(model="qwen3-1.7b", seed=42, question="post-hoc", complete=True)
    differences = pd.concat([differences, differences.assign(seed=43, difference=7.0)])
    reading = [
        ("confirmedflipped_dpo", np.nan, 19.142975, "gains"),
        ("confirmed_dpo", "selective_dpo", 1.504709, "none"),
    ]
    readings = pd.DataFrame(reading, columns=["method", "baseline", "value", "reading"])
    readings = readings.assign(model="qwen3-1.7b", seed=42)
    tables = {"benchmarks": pd.concat([runs, *others]), "differences": differences, "readings": readings}
    return tables | {"direction": direction_rows()}


def test_numbers_round_half_up_from_their_digits_with_a_true_minus_and_differences_carry_a_sign():
    rounded = [eval_table.rounded(x, 2) for x in (6.925, 6.95625, -0.286207)]  # in binary, 6.925 rounds to 6.92
    signed = [docs_tables.signed(x, decimals) for x, decimals in ((0, 2), (1.504709, 6), (-2.7805, 2))]
    assert rounded == ["6.93", "6.96", "−0.29"] and signed == ["+0.00", "+1.504709", "−2.78"]


def test_a_benchmark_table_has_a_row_per_run_of_its_size_and_seed_and_a_column_per_benchmark_and_judge():
    table = docs_tables.benchmark_table(results()["benchmarks"], "qwen3-1.7b", "42")
    assert list(table.columns) == [
        "Method",
        "AlpacaEval LC, Luna",
        "AlpacaEval LC, DeepSeek",
        "MT-Bench, Luna",
        "MT-Bench, DeepSeek",
        "Arena-Hard-Auto, DeepSeek",  # Luna scored no Arena-Hard-Auto here, and the retired GPT-4o has no column
    ]
    assert table.to_numpy().tolist() == [
        ["Full DPO", "16.3", "13.0", "6.93", "6.36", "7.7"],
        ["Audit DPO", "18.7", "15.0", "6.83", "6.44", "8.0"],
        ["Confirmed DPO (post-hoc)", "21.9", "—", "6.96", "—", "—"],  # judged by Luna only
    ]


def test_a_difference_table_lists_each_comparison_by_the_main_judge_in_order_a_missing_one_with_dashes():
    table = docs_tables.difference_table(results()["differences"], "qwen3-1.7b", "42", "post-hoc")
    assert list(table.columns) == ["Difference (1.7B, Luna)", "LC points", "90% interval", "95% interval"]
    assert table.to_numpy().tolist() == [
        ["Confirmed DPO (post-hoc) − Selective DPO", "+1.50", "[−0.29, 3.24]", "[−0.62, 3.60]"],
        ["Confirmed+Flipped DPO (post-hoc) − Audit DPO", "—", "—", "—"],
        ["Confirmed+Flipped DPO (post-hoc) − Selective DPO", "—", "—", "—"],
        ["Confirmed+Flipped DPO (post-hoc) − Confirmed DPO (post-hoc)", "−2.78", "[−4.25, −1.38]", "[−4.59, −1.12]"],
    ]


def test_a_reading_table_gives_each_method_s_measure_to_six_decimals_and_its_reading():
    table = docs_tables.reading_table(results()["readings"], "qwen3-1.7b", "42")
    assert table.to_numpy().tolist() == [
        ["Confirmed DPO (post-hoc)", "LC minus Selective DPO's: +1.504709", "none"],
        ["Confirmed+Flipped DPO (post-hoc)", "LC: 19.142975", "gains"],
    ]


def test_a_direction_table_lists_the_main_judge_first_its_pairs_in_order_and_a_dash_for_what_did_not_run():
    table = docs_tables.direction_table(results()["direction"], "qwen3-1.7b", "42")
    assert list(table.columns) == ["Difference (1.7B)", "Judge", "AlpacaEval LC", "MT-Bench", "Arena-Hard"] + [
        "LC and MT-Bench",
        "Arena-Hard and LC",
        "Arena-Hard and MT-Bench",
    ]
    assert table.to_numpy().tolist() == [
        ["Audit DPO − Full DPO", "Luna", "+2.38 [0.49, 4.26]", "+0.13 [−0.17, 0.43]", "—", "same", "—", "—"],
        ["Confirmed+Flipped DPO (post-hoc) − Audit DPO", "Luna", "+0.49 [−1.61, 2.57]", "−0.08 [−0.35, 0.21]"]
        + ["−1.50 [−3.25, 0.50]", "opposite", "opposite", "same"],
        ["Audit DPO − Full DPO", "DeepSeek", "+0.65 [−0.61, 2.05]", "+0.09 [−0.21, 0.38]", "—", "same", "—", "—"],
    ]


def outside(text: str) -> str:
    """Return the text with each block's inside left out, its markers kept."""
    return docs_tables.BLOCK.sub(lambda block: block[0].splitlines()[0] + docs_tables.END, text)


def test_only_the_text_between_the_markers_changes_and_a_second_pass_changes_nothing():
    found = docs_tables.filled(DOC, results())
    assert outside(found) == outside(DOC) and found != DOC
    assert docs_tables.filled(found, results()) == found
    blocks = [block[0].split("\n") for block in docs_tables.BLOCK.finditer(found)]
    assert blocks[0][2:4] == ["| Method | The rule's measure | Reading, from step 6's tables |", "|---|---|---|"]
    assert blocks[1][2:4] == [
        "| Method | AlpacaEval LC, Luna | AlpacaEval LC, DeepSeek | MT-Bench, Luna | MT-Bench, DeepSeek "
        "| Arena-Hard-Auto, DeepSeek |",
        "|---|---|---|---|---|---|",
    ]
    assert blocks[2][2].startswith("| Difference (1.7B) | Judge | AlpacaEval LC |") and len(blocks[2]) == 9
    assert all(block[-2:] == ["", docs_tables.END] for block in blocks)


@pytest.mark.parametrize(
    ("text", "error"),
    [
        (DOC.replace(docs_tables.END, "", 1), "needs a table in"),  # a block with no end
        (DOC.replace("results: readings", "results: votes"), "needs a table in"),  # a table no script draws
        (DOC.replace("model=qwen3-1.7b", "model=qwen3-4b", 1), "no results for <!-- results: readings model=qwen3-4b"),
        (DOC.replace("seed=42", "seed=7"), "no results for <!-- results: readings model=qwen3-1.7b seed=7"),
        (f"{docs_tables.START}differences model=qwen3-1.7b seed=42 question=Q2 -->\n{docs_tables.END}\n", "no results"),
    ],
)
def test_a_block_with_no_end_an_unknown_table_or_no_rows_stops(text, error):
    with pytest.raises(SystemExit, match=error):
        docs_tables.filled(text, results())


def test_a_run_not_judged_in_full_stops_rather_than_show_its_partial_scores():
    tables = results()
    tables["benchmarks"].loc[tables["benchmarks"].judge == DS, "complete"] = False
    with pytest.raises(SystemExit, match=r"not judged in full, so not shown: \[\{'model': 'qwen3-1.7b', 'seed': 42"):
        docs_tables.filled(DOC, tables)


def test_two_judges_with_one_short_name_stop_rather_than_share_a_column(monkeypatch):
    monkeypatch.setitem(audit_dpo.eval.config.JUDGE_NAMES, "deepseek-v5", ("DeepSeek V5", "DeepSeek"))
    tables = results()
    tables["benchmarks"] = pd.concat([tables["benchmarks"], tables["benchmarks"].assign(judge="deepseek-v5")])
    with pytest.raises(SystemExit, match=r"are named \['Luna', 'DeepSeek', 'DeepSeek'\]"):
        docs_tables.filled(DOC, tables)


def test_a_judge_with_no_display_name_stops():
    tables = results()
    tables["benchmarks"] = tables["benchmarks"].replace({DS: "deepseek-v5"})
    with pytest.raises(SystemExit, match=r"no display name for \['deepseek-v5'\]"):
        docs_tables.filled(DOC, tables)


def test_reproduce_flags_a_stale_table_until_make_figures_rewrites_it(monkeypatch, tmp_path):
    monkeypatch.setattr(audit_dpo.config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(audit_dpo.config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(docs_tables, "DOCS", tmp_path / "overview.md")
    audit_dpo.config.RESULTS.mkdir()  # empty: the tables are read from elsewhere, so none is a stray
    for kind, table in results().items():
        path = tmp_path / f"{kind}.csv"
        table.to_csv(path, index=False)
        monkeypatch.setitem(docs_tables.TABLES, kind, (path, docs_tables.TABLES[kind][1]))
    docs_tables.DOCS.write_text(DOC, encoding="utf-8")
    assert reproduce.compare(docs_tables.outputs())[docs_tables.DOCS] is False
    docs_tables.main()
    assert all(reproduce.compare(docs_tables.outputs()).values())
    assert outside(docs_tables.DOCS.read_text(encoding="utf-8")) == outside(DOC)


def test_the_docs_tables_draw_from_the_results_files_and_redrawing_them_changes_nothing():
    text = docs_tables.outputs()[docs_tables.DOCS]
    assert len(docs_tables.BLOCK.findall(text)) == 6
    assert outside(text) == outside(docs_tables.DOCS.read_text(encoding="utf-8"))
    frames = {kind: pd.read_csv(path) for kind, (path, _) in docs_tables.TABLES.items()}
    assert docs_tables.filled(text, frames) == text
