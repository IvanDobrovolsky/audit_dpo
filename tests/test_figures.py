"""Tests of the figures: names for every key in config order, complete runs, the counts and gaps, byte-stable files."""

import itertools
import json

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text

import audit_dpo.config
import audit_dpo.eval.config
import audit_dpo.panel.config
from audit_dpo.analysis import agreement, comparison, composition
from audit_dpo.eval import score
from audit_dpo.figures import audit, difficulty_map, engineering, eval_table, length, overview, rank_agreement, style


def test_every_key_has_a_display_name_next_to_its_definition():
    assert list(audit_dpo.config.ARM_NAMES) == ["sft", *audit_dpo.config.TRAINING_SETS]
    assert list(audit_dpo.config.MODEL_NAMES) == list(audit_dpo.config.TRAINED_MODELS)
    assert set(audit_dpo.eval.config.JUDGES) <= set(audit_dpo.eval.config.JUDGE_NAMES)
    assert audit_dpo.eval.config.MAIN_JUDGE in audit_dpo.eval.config.JUDGES
    assert list(audit_dpo.eval.config.BENCHMARK_NAMES) == list(audit_dpo.eval.config.BENCHMARK_JUDGES)
    assert list(audit_dpo.panel.config.JUDGE_NAMES) == list(audit_dpo.panel.config.JUDGES)
    assert set(audit_dpo.config.ARM_NAMES) <= set(style.COLORS)
    assert set(audit_dpo.config.MODEL_NAMES) <= set(style.MODEL_COLORS)
    for keys, names in (
        (audit_dpo.eval.config.JUDGES, audit_dpo.eval.config.JUDGE_NAMES),  # the judges run, each with its own names
        (audit_dpo.panel.config.JUDGES, audit_dpo.panel.config.JUDGE_NAMES),
        (audit_dpo.config.ARM_NAMES, audit_dpo.config.ARM_NAMES),
        (audit_dpo.config.MODEL_NAMES, audit_dpo.config.MODEL_NAMES),
    ):
        assert style.ordered(keys, names)


def test_keys_come_in_their_names_order_the_main_judge_first_and_an_unnamed_key_stops():
    names = {"b": "B", audit_dpo.eval.config.MAIN_JUDGE: "Main", "a": "A"}
    assert style.ordered(["a", "b", "a", audit_dpo.eval.config.MAIN_JUDGE], names) == [
        audit_dpo.eval.config.MAIN_JUDGE,
        "b",
        "a",
    ]
    with pytest.raises(SystemExit, match=r"no display name for \['c'\]"):
        style.ordered(["a", "c"], names)


def test_two_keys_with_the_same_short_or_full_name_stop_as_their_headers_or_legend_entries_would_repeat():
    names = {audit_dpo.eval.config.MAIN_JUDGE: ("Main", "M"), "x": ("X one", "X"), "y": ("X two", "X")}
    assert style.ordered(["y", audit_dpo.eval.config.MAIN_JUDGE], names) == [audit_dpo.eval.config.MAIN_JUDGE, "y"]
    with pytest.raises(SystemExit, match=r"\['x', 'y'\] are named \['X', 'X'\]"):
        style.ordered(["x", "y"], names)
    with pytest.raises(SystemExit, match=r"are named \['A', 'A'\]"):
        style.ordered(["a", "b"], {"a": "A", "b": "A"})


def benchmark_rows(**columns: list) -> pd.DataFrame:
    """Return benchmark rows of one size, seed 42 and judged in full unless the columns say otherwise."""
    return pd.DataFrame({"model": "qwen3-1.7b", "seed": 42, "judge": "gpt-6-luna", "complete": True} | columns)


def test_rows_of_a_run_not_judged_in_full_stop_naming_it_complete_rows_pass_and_a_retired_judge_s_are_left_out():
    rows = benchmark_rows(arm=["full_dpo", "audit_dpo"], complete=[True, True])
    assert eval_table.judged(rows).equals(rows)
    retired = benchmark_rows(arm=["full_dpo"], judge=list(audit_dpo.eval.config.RETIRED), complete=False)
    assert eval_table.judged(pd.concat([rows, retired])).equals(rows)  # not shown, so its partial scores stop nothing
    rows = benchmark_rows(arm=["full_dpo", "audit_dpo", "audit_dpo"], complete=[True, False, False])
    with pytest.raises(SystemExit, match=r"not judged in full, so not shown: \[\{'model': 'qwen3-1.7b', 'seed': 42"):
        eval_table.judged(rows)


def test_the_figures_stop_on_a_size_with_more_than_one_seed():
    rows = benchmark_rows(arm=["full_dpo", "audit_dpo"])
    assert eval_table.one_seed(rows) is rows
    with pytest.raises(SystemExit, match=r"one seed per size, but the results hold \{'qwen3-1.7b': 2\} seeds"):
        eval_table.one_seed(pd.concat([rows, rows.assign(seed=43)]))


def test_every_key_in_the_results_files_has_a_display_name():
    runs, differences = pd.read_csv(score.OUT), pd.read_csv(comparison.OUT)
    for table in (runs, differences):
        style.ordered(table.judge, audit_dpo.eval.config.JUDGE_NAMES)
        style.ordered(table.model, audit_dpo.config.MODEL_NAMES)
        style.ordered(table.arm, audit_dpo.config.ARM_NAMES)
    style.ordered(differences.baseline, audit_dpo.config.ARM_NAMES)
    style.ordered(pd.read_csv(composition.OUT).method, audit_dpo.config.ARM_NAMES)
    style.ordered(pd.read_csv(agreement.BINS).model, audit_dpo.config.MODEL_NAMES)
    summary = json.loads((audit_dpo.config.RESULTS / "panel_summary.json").read_text(encoding="utf-8"))
    style.ordered([row["judge"] for row in summary["job_counts"]], audit_dpo.panel.config.JUDGE_NAMES)


def test_the_difficulty_shares_leave_out_pairs_with_a_missing_verdict_and_sum_to_one_per_bin():
    counts = {f"against_{k}": [0] * 2 for k in range(7)} | {"missing": [5, 0]}
    counts |= {"against_1": [1, 0], "against_2": [3, 0], "against_6": [0, 2]}
    bins = pd.DataFrame({"slice": ["H50"] * 2, "pct_lo": [96, 98], **counts})
    shares = difficulty_map.shares(bins)["H50"]
    assert shares.loc[96].tolist() == pytest.approx([0, 1, 0, 0, 0])  # one and two verdicts against both lean to it
    assert shares.loc[98].tolist() == pytest.approx([0, 0, 0, 0, 1]) and len(shares) == 2


def test_each_run_s_gap_is_its_score_minus_full_dpo_s_for_the_same_judge_and_a_missing_run_is_empty():
    runs = pd.DataFrame(
        {
            "arm": ["audit_dpo", "full_dpo", "full_dpo"],
            "judge": ["gpt-4o", "gpt-4o", "deepseek-v4.1-flash"],
            "ae_lc_win_rate": [12.5, 10.0, 8.0],
            "mt_average": [6.5, 6.0, 5.0],
        }
    )
    values, gap = eval_table.gaps(runs, ["gpt-4o", "deepseek-v4.1-flash"])
    assert values.index.tolist() == ["full_dpo", "audit_dpo"]  # only this size's runs, in the paper's order
    assert gap.loc["audit_dpo", ("ae_lc_win_rate", "gpt-4o")] == 2.5
    assert np.isnan(values.loc["audit_dpo", ("mt_average", "deepseek-v4.1-flash")])  # drawn as a dash


def test_the_planned_methods_set_each_colour_scale_and_the_bold_and_a_post_hoc_run_takes_neither():
    runs = benchmark_rows(
        arm=["full_dpo", "selective_dpo", "confirmed_dpo"], ae_lc_win_rate=[10.0, 12.0, 20.0], mt_average=[6, 5, 6.0]
    )
    values, gap = eval_table.gaps(runs, ["gpt-6-luna"])
    ax = style.figure(2).subplots()
    eval_table.draw_cells(ax, values, gap, 0, eval_table.row_tops(list(values.index)))
    bold = [text.get_text() for text in ax.texts if text.get_fontweight() == "bold"]
    assert bold == ["12.0", "6.00"]  # Selective DPO's LC and Full DPO's MT-Bench, not Confirmed DPO's higher or tie
    colours = [patch.get_facecolor() for patch in ax.patches]
    end = tuple(eval_table.GAPS(1.0))
    assert colours[1] == colours[2] == end  # the 2-point gap ends the scale; the post-hoc 10 points do not widen it


def test_the_post_hoc_runs_sit_apart_below_the_planned_ones():
    arms = ["sft", "full_dpo", *audit_dpo.config.ADDED_BACK]
    tops = eval_table.row_tops(arms)
    assert tops["full_dpo"] - tops["sft"] == 1 and min(tops[arm] for arm in audit_dpo.config.ADDED_BACK) == 2.3


def test_a_missing_length_control_stops_rather_than_leave_out_its_point_and_an_unjudged_size_is_marked():
    rows = [
        {"model": "qwen3-1.7b", "arm": arm, "judge": judge, "baseline": "selective_dpo"}
        | {"difference": 1.0, "ci95_low": -1.0, "ci95_high": 3.0}
        for arm in ("len50_dpo", "easylen50_dpo")
        for judge in ("gpt-4o", "deepseek-v4.1-flash")
    ]
    length.draw_gain(style.figure(2).subplots(), pd.DataFrame(rows))
    with pytest.raises(SystemExit, match=r"no Q3 LC difference for \[\('qwen3-1.7b', 'easylen50_dpo', 'deepseek-v4"):
        length.draw_gain(style.figure(2).subplots(), pd.DataFrame(rows[:-1]))
    smaller = [row | {"model": "qwen3-0.6b"} for row in rows if row["judge"] == "gpt-4o"]  # DeepSeek not yet
    ax = style.figure(2).subplots()
    length.draw_gain(ax, pd.DataFrame(rows + smaller))
    assert [t.get_text() for t in ax.texts].count("DeepSeek: not judged yet") == 2  # one per length control


def test_every_label_of_the_length_figure_lies_inside_its_page_and_its_legend_below_its_panels():
    with matplotlib.rc_context(style.STYLE):
        fig = length.draw(*length.read())
        fig.draw(FigureCanvasAgg(fig).get_renderer())
        # tick labels are left out: one past its axis's end keeps a place it is never drawn at
        ticks = [label for ax in fig.axes for label in (*ax.get_xticklabels(), *ax.get_yticklabels())]
        boxes = [(t.get_text(), t.get_window_extent()) for t in fig.findobj(Text) if t.get_text() and t not in ticks]
        assert [text for text, box in boxes if not (fig.bbox.contains(*box.p0) and fig.bbox.contains(*box.p1))] == []
        (legend,) = fig.legends
        assert not any(legend.get_window_extent().overlaps(ax.get_window_extent()) for ax in fig.axes)


def test_the_overview_reads_its_counts_from_the_results_in_config_order():
    counts = overview.read_counts()
    assert counts.pairs == audit_dpo.config.N_PAIRS and counts.panel == list(audit_dpo.panel.config.JUDGES)
    assert list(counts.sets.index) == list(audit_dpo.config.TRAINING_SETS)
    assert list(counts.sets.index[counts.sets.flipped > 0]) == list(audit_dpo.config.SWAPPING)  # the flips' arrows
    # the study's final design: every model, each with every run any model has, in config order, judged yet or not
    planned = set(itertools.chain(*audit_dpo.config.MODEL_ARMS.values()))
    assert counts.models == list(audit_dpo.config.MODEL_ARMS)
    assert counts.arms == [arm for arm in audit_dpo.config.ARM_NAMES if arm in planned] and counts.arms[0] == "sft"
    judges = set(pd.read_csv(score.OUT).judge) - set(audit_dpo.eval.config.RETIRED)  # a retired judge is not shown
    assert counts.judges[0] == audit_dpo.eval.config.MAIN_JUDGE and set(counts.judges) == judges
    assert overview.set_lines(counts.sets) == ["flipped: 4,213", "30,340–60,679 pairs"]


def test_the_lines_under_the_training_sets_give_each_flip_count_then_the_size_range():
    sets = pd.DataFrame({"pairs": [30340, 60679, 43804], "flipped": [0, 4213, 100]}, index=["a", "b", "c"])
    assert overview.set_lines(sets) == ["flipped: 100, 4,213", "30,340–60,679 pairs"]


def test_the_lines_under_the_benchmarks_give_the_main_judge_alone_then_the_others_two_a_line():
    assert overview.judge_lines(["GPT-6 Luna"]) == ["judges:", "GPT-6 Luna"]
    assert overview.judge_lines(["GPT-6 Luna", "DeepSeek"]) == ["judges:", "GPT-6 Luna,", "DeepSeek"]
    assert overview.judge_lines(["GPT-6 Luna", "DeepSeek", "Hy4"]) == ["judges:", "GPT-6 Luna,", "DeepSeek, Hy4"]
    assert overview.judge_lines(["GPT-6 Luna", "A", "B", "C"]) == ["judges:", "GPT-6 Luna,", "A, B,", "C"]


def placed(draw):
    """Return each text a figure draws with its box, laid out as in its PDF, and those whose box leaves the page."""
    with matplotlib.rc_context(style.STYLE):
        fig = draw()
        renderer = FigureCanvasAgg(fig).get_renderer()
        fig.draw(renderer)  # places a constrained figure's axes
        texts = [
            (t.get_text(), t.get_window_extent(renderer)) for t in fig.findobj(Text) if t.get_visible() and t.get_text()
        ]
    return texts, [text for text, box in texts if not (fig.bbox.contains(*box.p0) and fig.bbox.contains(*box.p1))]


def test_every_text_of_the_overview_lies_inside_its_page():
    texts, outside = placed(lambda: overview.draw(overview.read_counts()))
    assert texts and outside == []


def test_the_judges_box_names_each_api_then_its_judges_in_use_the_main_one_first_and_no_retired_one():
    config = audit_dpo.eval.config
    rows = engineering.judge_rows()
    apis = [index for index, (_, size, _) in enumerate(rows) if size == engineering.SMALL]  # each API's row
    served = {rows[i][0]: [text for text, _, _ in rows[i + 1 : j]] for i, j in itertools.pairwise([*apis, len(rows)])}
    in_use = set(config.JUDGES) - set(config.RETIRED)
    apis_of = {config.JUDGE_NAMES[judge][1]: engineering.PROVIDERS[config.API[judge]] for judge in in_use}
    assert apis[0] == 0 and len(served) == len(apis) and rows[1][0] == config.JUDGE_NAMES[config.MAIN_JUDGE][1]
    assert {name: api for api, names in served.items() for name in names} == apis_of
    assert sum(map(len, served.values())) == len(apis_of)  # each judge once


def test_every_text_of_the_engineering_figure_lies_inside_its_page_and_none_overlaps_another():
    texts, outside = placed(engineering.draw)
    assert texts and outside == []
    assert [(a, b) for (a, box), (b, other) in itertools.combinations(texts, 2) if box.overlaps(other)] == []


def test_the_readme_shows_the_svg_of_each_figure_drawn_for_it():
    readme = (audit_dpo.config.REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for path in README:
        assert f'src="{path.relative_to(audit_dpo.config.REPO_ROOT).as_posix()}"' in readme


def test_every_text_of_the_benchmark_tables_lies_inside_its_page_and_none_overlaps_another():
    results = eval_table.one_seed(eval_table.judged(pd.read_csv(score.OUT)))
    texts, outside = placed(lambda: eval_table.draw(results))
    assert texts and outside == []
    assert [(a, b) for (a, box), (b, other) in itertools.combinations(texts, 2) if box.overlaps(other)] == []


def test_the_audit_panel_reads_each_estimate_with_its_interval():
    report = {
        "precision": {"precision": {"p": 0.76, "lo": 0.6, "hi": 0.9}, "length_rule_agrees_with_majority": {"p": 0.5}},
        "estimates": {"all_h50": {key: {"theta": 0.4, "lo": 0.3, "hi": 0.5} for key in ("l_1", "l_star", "l_0")}},
    }
    rows = {label: value for _, label, value, _ in audit.estimates(report)}
    assert rows["Precision of the flips"] is None and rows["Authors agree"]["p"] == 0.76  # a header, then its rows
    assert rows["Active PPI (l = 1)"] == {"p": 0.4, "lo": 0.3, "hi": 0.5}  # active PPI's theta, under p


def is_paper_pdf(data: bytes) -> bool:
    """Return whether the bytes are a PDF with no creation date, no Type 3 font and no raster image.

    Conference checks reject Type 3 fonts; a raster image's bytes differ between systems, so reproduce would fail.
    """
    return data.startswith(b"%PDF") and not any(
        mark in data for mark in (b"/CreationDate", b"/Type3", b"/Subtype /Image")
    )


README = (overview.SVG, engineering.SVG)  # the figures the README shows, which GitHub shows only as images


def is_readme_svg(data: bytes) -> bool:
    """Return whether the bytes are an SVG with no date, no raster image and no text left for a browser's own font."""
    return data.startswith(b"<?xml") and not any(mark in data for mark in (b"<dc:date>", b"<image", b"<text"))


@pytest.mark.parametrize("module", [overview, engineering, difficulty_map, length, audit, eval_table, rank_agreement])
def test_each_figure_is_one_byte_stable_pdf_drawn_from_the_results_files_and_the_readme_s_also_an_svg(module):
    first = module.figures()
    assert first == module.figures() and is_paper_pdf(first.pop(module.OUT))
    assert list(first) == [path for path in README if path.stem == module.OUT.stem]
    assert all(map(is_readme_svg, first.values()))
