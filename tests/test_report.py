"""Tests of the report: docs/overview.md shows every results file, each show line draws, the checks and rows."""

import importlib.util

import pytest

import audit_dpo.config
from audit_dpo import reproduce
from audit_dpo.analysis import composition
from audit_dpo.eval import state
from audit_dpo.figures import docs_tables

ROOT, RESULTS = audit_dpo.config.REPO_ROOT, audit_dpo.config.RESULTS


@pytest.fixture(scope="module")
def report():
    spec = importlib.util.spec_from_file_location("report", ROOT / "notebooks" / "report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(item):
    """Return the results file a show line's item or a result table's kind reads."""
    if item == "table-one":
        return composition.OUT
    return docs_tables.TABLES[item][0] if item in docs_tables.TABLES else RESULTS / item


def test_the_overview_shows_every_results_file_and_each_show_line_draws(report):
    text = docs_tables.DOCS.read_text(encoding="utf-8")
    shows = report.SHOW.findall(text)
    kinds = [match[1] for match in docs_tables.BLOCK.finditer(text)]
    files = {path for path in RESULTS.iterdir() if path.is_file() and not path.name.startswith(".")}
    files = {path.with_suffix(".pdf") if path.suffix == ".svg" else path for path in files}  # the README's copies
    assert {read(item) for item in [*kinds, *(item for item, _ in shows)] if item != "panel-prompt"} == files
    assert all(report.result(item, arguments) for item, arguments in shows)


def test_trees_leave_out_the_agreement_of_each_pair_of_authors(report):
    tree = {
        "authors": {"pairwise": {"rater1~rater2": {"p": 0.5}}, "gwet_ac1": {"value": 0.2}},
        "pairwise_agreement": {},
    }
    assert report.without_raters(tree) == {"authors": {"gwet_ac1": {"value": 0.2}}, "pairwise_agreement": {}}


def test_files_not_recomputed_are_not_checked_until_the_eval_check_and_then_have_no_script(report):
    found = {RESULTS / "eval_benchmarks.csv": True, RESULTS / "analysis_comparison.csv": False, ROOT / "new.md": None}
    before, after = (report.file_states(found, everything).set_index("File").State for everything in (False, True))
    assert list(before[["results/eval_benchmarks.csv", "results/analysis_comparison.csv", "new.md"]]) == [
        "current",
        "stale",
        "missing",
    ]
    assert (before["results/panel_audit.json"], after["results/panel_audit.json"]) == ("not checked", "no script")
    assert before.iloc[-1] == "current"  # what to act on comes first


def test_a_check_keeps_only_the_files_it_made(report, monkeypatch):
    made = {RESULTS / "panel_audit.json": "a", RESULTS / "length_subsets.csv": "b"}
    others = {RESULTS / "eval_benchmarks.csv": False}  # compare marks every other results file as having no script
    monkeypatch.setattr(reproduce, "compare", lambda found: dict.fromkeys(found, True) | others)
    assert report.checked(made) == dict.fromkeys(made, True)


def test_a_model_s_row_names_its_judges_what_arena_hard_waits_for_and_its_next_step(report):
    owed = {"gpt-6-luna": 9, "deepseek-v4.1-flash": 0}
    found = state.State(model="qwen3-1.7b", missing=[], owed=owed, arena_hard=[], unpinned=[], unpublished=[])
    row = report.model_row(found, ["a run has no replies"])
    assert (row["Calls owed"], row["Arena-Hard-Auto waits for"]) == ("GPT-6 Luna 9", "a run has no replies")
    assert row["Next step"] == "make pipeline MODEL=qwen3-1.7b PAY=True"


def test_the_report_finds_the_show_lines_of_a_checkout_with_windows_line_endings(report):
    text = "Intro\n<!-- show: table-one -->\nAfter\n"
    assert len(report.rendered(text.replace("\n", "\r\n"))) == len(report.rendered(text)) == 3


def test_each_result_shown_is_titled_from_the_readme_and_the_overview_folds_all_but_its_report_and_results(report):
    shown = [item for item, _ in report.SHOW.findall(docs_tables.DOCS.read_text(encoding="utf-8"))]
    assert all(report.described(item).split(": ", 1)[1] for item in shown if item.endswith((".json", ".csv", ".pdf")))
    text = "# Title\n\nIntro\n\n## Report\n\nText\n\n## Data\n\nThe plan\n\n## Results\n\nNumbers\n"
    folded = ["marimo-accordion" in part.text for part in report.sections(text)]
    assert folded == [False, False, True, False]  # the intro, the Report, Data folded, the Results
