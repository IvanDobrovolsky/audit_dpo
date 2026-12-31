"""Report: what is out of date, then docs/overview.md with every result it names drawn from results/."""

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")

with app.setup:
    import json
    import re
    from pathlib import Path

    import marimo
    import pandas as pd
    from pydantic import JsonValue

    import audit_dpo.config
    import audit_dpo.eval.config
    import audit_dpo.panel.config
    from audit_dpo import reproduce
    from audit_dpo.analysis import composition
    from audit_dpo.eval import state
    from audit_dpo.figures import docs_tables, eval_table, style
    from audit_dpo.panel import audit

    RESULTS, ROOT, JUDGES = audit_dpo.config.RESULTS, audit_dpo.config.REPO_ROOT, audit_dpo.eval.config.JUDGE_NAMES
    SHOW = re.compile(
        r"^<!-- show: ([\w.-]+)((?: \w+=[\w.-]+)*) -->$", re.MULTILINE
    )  # where docs/overview.md shows a result
    STATES = {True: "current", False: "stale", None: "missing"}  # a file against what its script makes now
    LINKED = re.compile(r"\[`([\w.-]+)`\]\(results/")  # a results file a row of the README's tables links
    OPEN = ("## Report", "## Results")  # the overview's sections shown open; the others are folded
    H50 = audit_dpo.config.H50
    TABLE_ONE = {  # Table 1's columns in analysis_composition.csv, in the report's order
        "pairs": "Pairs",
        "easy_half": "From Easy-50",
        "difficult_half": f"From {H50}",
        "flipped": "Flipped",
        "difficult_reversed": f"{H50} Reversed",
        "difficult_contested": f"{H50} Contested",
        "difficult_confirmed": f"{H50} Confirmed",
        "difficult_missing": f"{H50} Missing",
    }


@app.function
def load(name: str) -> JsonValue:
    """Return a JSON file of results/."""
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


@app.function
def without_raters(node: JsonValue) -> JsonValue:
    """Return a results tree without its "pairwise" entries: the agreement of each pair of authors."""
    if isinstance(node, dict):
        return {key: without_raters(value) for key, value in node.items() if key != "pairwise"}
    return node


@app.function
def described(name: str) -> str:
    """Return a results file's name and what it is: the last cell of the README row that links it."""
    rows = [line for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines() if LINKED.search(line)]
    what = {found: row.rstrip(" |").rsplit("|", 1)[1].strip() for row in rows for found in LINKED.findall(row)}
    return f"{name}: {what[name]}"


@app.function
def files(name: str) -> marimo.Html:
    """Return a results/ file folded under its name and what it is: a JSON file as a tree, a CSV file as a table."""
    if name.endswith(".json"):
        return marimo.accordion({described(name): marimo.json(without_raters(load(name)))})
    table = pd.read_csv(RESULTS / name)
    shown = eval_table.in_use(table) if "judge" in table else table  # a retired judge's scores are not shown
    return marimo.accordion({described(name): marimo.ui.table(shown, selection=None)})


@app.function
def figure(name: str) -> marimo.Html:
    """Return a figure of results/ under its name and what it is, as wide as twice its width in points."""
    box = re.search(rb"/MediaBox\s*\[\s*0 0 ([\d.]+) ([\d.]+)", (RESULTS / name).read_bytes())
    width, height = float(box[1]), float(box[2])
    frame = f"{(2 * width - 24) * height / width + 80:.0f}px"
    return marimo.vstack(
        [marimo.md(f"**{described(name)}**"), marimo.pdf(RESULTS / name, width=f"{2 * width:.0f}px", height=frame)]
    )


@app.function
def sizes(rows: pd.DataFrame) -> list[tuple[str, str]]:
    """Return a results table's model sizes in config order, each with each of its seeds."""
    found = rows[["model", "seed"]].drop_duplicates()
    models = style.ordered(found.model, audit_dpo.config.MODEL_NAMES)
    return [(model, str(seed)) for model in models for seed in sorted(found[found.model == model].seed)]


@app.function
def drawn(kind: str, **args: str) -> list[marimo.Html]:
    """Return a kind of docs/overview.md result table for each size and seed, drawn from results/ as the docs are."""
    path, draw = docs_tables.TABLES[kind]
    rows = pd.read_csv(path)
    tables = [draw(rows, model, seed, **args) for model, seed in sizes(rows)]
    return [marimo.md(docs_tables.markdown(table)) for table in tables if not table.empty]


@app.function
def table_one() -> marimo.Html:
    """Return Table 1: each method's pairs, where they come from, and its H50 pairs by panel class."""
    sets = pd.read_csv(composition.OUT).set_index("method")
    sets = sets.loc[style.ordered(sets.index, audit_dpo.config.ARM_NAMES), list(TABLE_ONE)]
    table = sets.map("{:,}".format).rename(index=docs_tables.method_name, columns=TABLE_ONE)
    return marimo.md(docs_tables.markdown(table.reset_index(names="Method")))


@app.function
def result(item: str, arguments: str) -> list[marimo.Html]:
    """Return what a show line names: a figure, JSON or CSV file of results/, Table 1, the panel's prompt or a table."""
    if item.endswith(".pdf"):
        return [figure(item)]
    if item.endswith((".json", ".csv")):
        return [files(item)]
    if item == "table-one":
        return [table_one()]
    if item == "panel-prompt":
        return [marimo.plain_text(audit_dpo.panel.config.PROMPT)]
    return drawn(item, **dict(argument.split("=") for argument in arguments.split()))


@app.function
def rendered(text: str) -> list[marimo.Html]:
    """Return a doc's text with each show line replaced by the result it names."""
    parts = SHOW.split(text.replace("\r\n", "\n"))  # the text before the first show line, then each line's three parts
    shown = [marimo.md(parts[0])]
    for item, arguments, after in zip(parts[1::3], parts[2::3], parts[3::3], strict=True):
        shown += [*result(item, arguments), marimo.md(after)]
    return shown


@app.function
def sections(text: str) -> list[marimo.Html]:
    """Return the overview with its results drawn in: the sections in OPEN shown, each other folded under its heading."""
    shown = []
    for part in re.split(r"^(?=## )", text.replace("\r\n", "\n"), flags=re.MULTILINE):
        heading = part.split("\n", 1)[0]
        folded = heading.startswith("## ") and heading not in OPEN
        shown += [marimo.accordion({heading[3:]: marimo.vstack(rendered(part))})] if folded else rendered(part)
    return shown


@app.function
def benchmarks() -> list[marimo.Html]:
    """Return each size and seed's benchmark scores under its name, the table docs/overview.md's Results draws."""
    rows = pd.read_csv(docs_tables.TABLES["benchmarks"][0])
    return [
        marimo.md(
            f"**{audit_dpo.config.MODEL_NAMES[model][0]}**, seed {seed}\n\n"
            + docs_tables.markdown(docs_tables.benchmark_table(rows, model, seed))
        )
        for model, seed in sizes(rows)
    ]


@app.function
def checked(made: dict[Path, str | bytes]) -> dict[Path, bool | None]:
    """Return whether each file holds the bytes its script makes now (None if missing), and nothing on other files."""
    return {path: same for path, same in reproduce.compare(made).items() if path in made}


@app.function
def file_states(found: dict[Path, bool | None], everything: bool) -> pd.DataFrame:
    """Return each file found current, stale or missing, and each other results file: no script, or not checked."""
    rest = sorted(p for p in RESULTS.iterdir() if p.is_file() and p not in found and not p.name.startswith("."))
    states = [STATES[same] for same in found.values()] + ["no script" if everything else "not checked"] * len(rest)
    table = pd.DataFrame({"File": [path.relative_to(ROOT).as_posix() for path in [*found, *rest]], "State": states})
    return table.sort_values("State", key=lambda column: column == "current", kind="stable")


@app.function
def counted(states: pd.Series, good: str) -> marimo.Html:
    """Return a callout counting the rows in each state: green when every row is good, amber otherwise."""
    counts = states.value_counts()
    text = ", ".join(f"{n} {name}" for name, n in counts.items())
    return marimo.callout(marimo.md(text), kind="success" if set(counts.index) == {good} else "warn")


@app.function
def model_row(found: state.State, waits: list[str]) -> dict[str, str]:
    """Return where a model's runs stand, from runs/ and the pins, and the command that does its next step."""
    arms, judging = audit_dpo.config.MODEL_ARMS[found.model], found.model in audit_dpo.eval.config.ARENA_HARD_MODELS
    return {
        "Model": audit_dpo.config.MODEL_NAMES[found.model][0],
        "Replies": f"{len(arms) - len(found.missing)} of {len(arms)} runs",
        "Calls owed": ", ".join(f"{JUDGES[judge][0]} {n:,}" for judge, n in found.owed.items() if n) or "none",
        "Arena-Hard-Auto": f"judging {'on' if judging else 'off'}; replies of {len(found.arena_hard)} runs",
        "Arena-Hard-Auto waits for": "; ".join(waits) or "nothing",
        "Checkpoints not pinned": str(len(found.unpinned)),
        "Files not published": str(len(found.unpublished)),
        "Next step": state.next_step(found, waits),
    }


@app.cell
def _():
    _models = pd.DataFrame([model_row(*found) for found in state.overview(audit_dpo.config.TRAINED_MODELS).values()])
    marimo.vstack(
        [
            marimo.md("# Status\n\n**Models**, from `runs/` and the pins."),
            marimo.ui.table(_models, selection=None),
        ]
    )
    return


@app.cell
def _():
    marimo.vstack(
        [
            marimo.md(
                "# Benchmark scores\n\nAlpacaEval 2's LC win rate (%) against GPT-4 Turbo, MT-Bench's score (1–10) and "
                "Arena-Hard-Auto's win rate (%) against GPT-4-0314, per judge; — where a judge has not judged the run."
            ),
            *benchmarks(),
        ]
    )
    return


@app.cell
def _():
    check_eval = marimo.ui.run_button(label="Check every file again, the eval results too")
    return (check_eval,)


@app.cell
def _(check_eval):
    _made = reproduce.panel_outputs() | reproduce.length_outputs() | reproduce.train_outputs()
    _made |= reproduce.figure_outputs() | (reproduce.eval_outputs() if check_eval.value else {})
    _states = file_states(audit.checks() | checked(_made), check_eval.value)
    marimo.vstack(
        [
            marimo.md(
                "**Files**, each against what its script makes now: a results file from the pinned inputs, a figure "
                "and the overview's tables from the results files."
            ),
            counted(_states.State, "current"),
            check_eval,
            marimo.accordion({f"Every file ({len(_states)})": marimo.ui.table(_states, selection=None)}),
        ]
    )
    return


@app.cell
def _():
    overview = marimo.watch.file(docs_tables.DOCS)
    return (overview,)


@app.cell
def _(overview):
    marimo.vstack(sections(overview.read_bytes().decode("utf-8")))
    return


if __name__ == "__main__":
    app.run()
