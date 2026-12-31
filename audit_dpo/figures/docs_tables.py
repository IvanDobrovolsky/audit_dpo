"""Write the result tables of docs/overview.md from the results files, each between its results markers."""

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

import audit_dpo.analysis.config
import audit_dpo.config
import audit_dpo.eval.config
import audit_dpo.log
from audit_dpo.analysis import comparison, direction, readings
from audit_dpo.eval import score
from audit_dpo.figures import eval_table, style

logger = logging.getLogger(__name__)

DOCS = audit_dpo.config.REPO_ROOT / "docs" / "overview.md"
START, END = "<!-- results: ", "<!-- end results -->"  # a block: START<table> <key>=<value>... -->, its table, END
HEADERS = {"ae_lc_win_rate": "AlpacaEval LC", "mt_average": "MT-Bench", "ah_win_rate": "Arena-Hard-Auto"}  # per score
POST_HOC = " (post-hoc)"  # after the name of a method in audit_dpo.config.ADDED_BACK


def method_name(arm: str) -> str:
    """Return a method's display name, marked as post-hoc if it was added after the first results."""
    return audit_dpo.config.ARM_NAMES[arm] + (POST_HOC if arm in audit_dpo.config.ADDED_BACK else "")


def pair_name(arm: str, baseline: str) -> str:
    """Return a comparison's display name: the method minus its baseline."""
    return f"{method_name(arm)} − {method_name(baseline)}"


def signed(value: float, decimals: int) -> str:
    """Return a difference rounded as eval_table.rounded does, with a + when it is 0 or more."""
    return ("+" if value >= 0 else "") + eval_table.rounded(value, decimals)


def interval(row: pd.Series, level: int) -> str:
    """Return a difference's interval at a level, 90 or 95, its ends to 2 decimals."""
    return f"[{eval_table.rounded(row[f'ci{level}_low'], 2)}, {eval_table.rounded(row[f'ci{level}_high'], 2)}]"


def run_rows(table: pd.DataFrame, model: str, seed: str) -> pd.DataFrame:
    """Return a results table's rows of one model size and seed, as a block's model= and seed= name them."""
    return table[(table.model == model) & (table.seed == int(seed))]


def benchmark_table(runs: pd.DataFrame, model: str, seed: str) -> pd.DataFrame:
    """Return one size and seed's scores, a row per run, a column per benchmark and judge that scored it at any size."""
    runs = eval_table.in_use(runs)
    judges = style.ordered(runs.judge, audit_dpo.eval.config.JUDGE_NAMES)
    scored = runs.groupby("judge")[list(HEADERS)].count() > 0
    runs = eval_table.judged(run_rows(runs, model, seed))
    arms = style.ordered(runs.arm, audit_dpo.config.ARM_NAMES)
    table = {"Method": [method_name(arm) for arm in arms]}
    for column, decimals, _ in [*eval_table.BENCHMARKS.values(), ("ah_win_rate", 1, "")]:  # Arena-Hard-Auto as LC
        scores = runs.pivot(index="arm", columns="judge", values=column).reindex(index=arms, columns=judges)
        for judge in [judge for judge in judges if scored.loc[judge, column]]:  # a run it did not judge: '—'
            header = f"{HEADERS[column]}, {audit_dpo.eval.config.JUDGE_NAMES[judge][1]}"
            table[header] = ["—" if np.isnan(x) else eval_table.rounded(x, decimals) for x in scores[judge]]
    return pd.DataFrame(table)


def difference_cells(found: pd.DataFrame, pair: tuple[str, str]) -> list[str]:
    """Return one comparison's LC difference and its 90% and 95% intervals, or a '—' each if it was not compared."""
    if pair not in found.index:
        return ["—"] * 3
    row = found.loc[pair]
    return [signed(row.difference, 2), interval(row, 90), interval(row, 95)]


def difference_table(rows: pd.DataFrame, model: str, seed: str, question: str) -> pd.DataFrame:
    """Return one size and seed's LC differences in a question's comparisons by the main judge, with their intervals."""
    judge = audit_dpo.eval.config.MAIN_JUDGE
    rows = run_rows(rows, model, seed)
    rows = rows[(rows.judge == judge) & (rows.question == question) & (rows.statistic == "ae_lc_win_rate")]
    found = eval_table.judged(rows).set_index(["arm", "baseline"])
    if found.empty:
        return pd.DataFrame()  # the block stops: it names no results
    cells = [
        [pair_name(arm, baseline), *difference_cells(found, (arm, baseline))]
        for arm, baseline in audit_dpo.analysis.config.COMPARISONS[question]
    ]
    title = f"Difference ({audit_dpo.config.MODEL_NAMES[model][1]}, {audit_dpo.eval.config.JUDGE_NAMES[judge][1]})"
    return pd.DataFrame(cells, columns=[title, "LC points", "90% interval", "95% interval"])


def reading_table(rows: pd.DataFrame, model: str, seed: str) -> pd.DataFrame:
    """Return one size and seed's readings by step 6's rule: each method, the rule's measure and its reading."""
    rows = run_rows(rows, model, seed).set_index("method")
    rows = rows.loc[style.ordered(rows.index, audit_dpo.config.ARM_NAMES)]
    measures = [
        f"LC minus {audit_dpo.config.ARM_NAMES[row.baseline]}'s: {signed(row.value, 6)}"
        if isinstance(row.baseline, str)
        else f"LC: {eval_table.rounded(row.value, 6)}"
        for row in rows.itertuples()
    ]
    names, read = [method_name(arm) for arm in rows.index], rows.reading.tolist()
    return pd.DataFrame({"Method": names, "The rule's measure": measures, "Reading, from step 6's tables": read})


def estimate(row: pd.Series, short: str) -> str:
    """Return one benchmark's difference, signed, to 2 decimals with its 95% interval, or '—' if it was not compared."""
    if np.isnan(row[short]):
        return "—"
    low, high = (eval_table.rounded(row[f"{short}_ci95_{end}"], 2) for end in ("low", "high"))
    return f"{signed(row[short], 2)} [{low}, {high}]"


def direction_cells(row: pd.Series, judge: str, arm: str, baseline: str) -> list[str]:
    """Return one judge and pair's cells: the pair, the judge, each benchmark's difference and their signs compared."""
    estimates = [estimate(row, short) for short in direction.STATISTICS]
    signs = ["—" if row[name] == "not run" else row[name] for name in direction.SIGNS]
    return [pair_name(arm, baseline), audit_dpo.eval.config.JUDGE_NAMES[judge][1], *estimates, *signs]


def direction_table(rows: pd.DataFrame, model: str, seed: str) -> pd.DataFrame:
    """Return one size and seed's differences by judge, the main one first, and pair, with their signs compared."""
    found = eval_table.judged(run_rows(rows, model, seed)).set_index(["judge", "arm", "baseline"])
    if found.empty:
        return pd.DataFrame()  # the block stops: it names no results
    judges = style.ordered(found.index.get_level_values("judge"), audit_dpo.eval.config.JUDGE_NAMES)
    keys = [(judge, *pair) for judge in judges for pair in audit_dpo.analysis.config.DIRECTION_PAIRS]
    cells = [direction_cells(found.loc[key], *key) for key in keys if key in found.index]
    columns = [f"Difference ({audit_dpo.config.MODEL_NAMES[model][1]})", "Judge", "AlpacaEval LC", "MT-Bench"]
    columns += ["Arena-Hard", "LC and MT-Bench", "Arena-Hard and LC", "Arena-Hard and MT-Bench"]
    return pd.DataFrame(cells, columns=columns)


TABLES = {  # each block's table: the results file it reads and how it draws it
    "benchmarks": (score.OUT, benchmark_table),
    "differences": (comparison.OUT, difference_table),
    "readings": (readings.OUT, reading_table),
    "direction": (direction.OUT, direction_table),
}
BLOCK = re.compile(
    rf"^{re.escape(START)}({'|'.join(TABLES)})((?: \w+=[\w.-]+)*) -->$.*?^{re.escape(END)}$", re.MULTILINE | re.DOTALL
)


def markdown(table: pd.DataFrame) -> str:
    """Return a table of text as Markdown: its header, a rule and a line per row."""
    lines = ["| " + " | ".join(cells) + " |" for cells in [list(table.columns), *table.to_numpy().tolist()]]
    return "\n".join([lines[0], "|" + "---|" * table.shape[1], *lines[1:]])


def block(match: re.Match[str], results: dict[str, pd.DataFrame]) -> str:
    """Return one block with its table drawn again from the results, between its unchanged markers."""
    kind, args = match[1], match[2]
    table = TABLES[kind][1](results[kind], **dict(arg.split("=") for arg in args.split()))
    if table.empty:
        raise SystemExit(f"docs: no results for {START}{kind}{args} -->")
    return f"{START}{kind}{args} -->\n\n{markdown(table)}\n\n{END}"


def filled(text: str, results: dict[str, pd.DataFrame]) -> str:
    """Return the text with every block's table drawn again from the results, and nothing outside a block changed."""
    starts, ends = (len(re.findall(rf"^{re.escape(mark)}", text, re.MULTILINE)) for mark in (START, END))
    new, blocks = BLOCK.subn(lambda match: block(match, results), text)
    if not blocks == starts == ends:  # counted before: a block missing its end would swallow the next one's start
        raise SystemExit(f"docs: each {START}<table> <key>=<value> --> needs a table in {list(TABLES)} and an {END}")
    return new


def outputs() -> dict[Path, str]:
    """Return docs/overview.md with its result tables drawn from the results files."""
    results = {kind: pd.read_csv(path) for kind, (path, _) in TABLES.items()}
    return {DOCS: filled(DOCS.read_text(encoding="utf-8"), results)}


def main() -> None:
    """Rewrite docs/overview.md if a result table in it differs from the results files, else leave it untouched."""
    for path, text in outputs().items():
        name = path.relative_to(audit_dpo.config.REPO_ROOT).as_posix()
        if path.read_text(encoding="utf-8") == text:
            logger.info("%s: its result tables are up to date", name)
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
            logger.info("wrote %s", name)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
