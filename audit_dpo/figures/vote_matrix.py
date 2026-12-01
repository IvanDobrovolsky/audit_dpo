"""Draw the vote matrix, the authors and the AI judges on each audited pair: results/figure_vote_matrix.pdf."""

import logging

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import audit_dpo.config
import audit_dpo.log
from audit_dpo.figures import style, votes
from audit_dpo.panel import config, reliability

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_vote_matrix.pdf"
AUTHORS = {"rater1": "Author 1", "rater2": "Author 2", "rater3": "Author 3"}
JUDGES = {"claude": "Claude Haiku 5.5", "gemini": "Gemini 3.1 Flash-Lite", "llama": "Llama 3.3 70B"}
FILL = {"C": style.CONFIRMED, "R": style.REVERSED, "S": "#D9D9D9", "X": "white"}  # S: the judge's two orders split
KEY = {"C": "prefers UF-chosen", "S": "the judge’s two orders split", "R": "prefers UF-rejected"}
PARTS = {"F": "Part F: the panel’s flips", "A": "Part A: unequal-probability draw"}
ROWS = {"rater1": 0, "rater2": 1, "rater3": 2, "majority": 3.55, "claude": 5.1, "gemini": 6.1, "llama": 7.1}
PART_GAP, RUN_GAP = 3, 0.45  # empty columns between Part F and Part A, and between runs of one class


def audited(audit: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Return the audited pairs with each judge's verdict, net score and class, Part F then Part A, each by net score."""
    table = audit.merge(pairs.drop(columns=["tie", "f", "cls"]), on="prompt_id", validate="one_to_one")
    verdicts = votes.judge_verdicts(table)
    side = verdicts.replace({"R": 1.0, "S": 0.5, "C": 0.0, "X": -1.0}).add_suffix("_side")
    table = pd.concat([table, verdicts, side], axis=1).assign(
        score=votes.net(verdicts),
        cls=votes.classes(votes.net(verdicts)),
        authors_r=(table[list(AUTHORS)] == "R").sum(axis=1),
        majority_r=table.majority == "R",
        part_rank=table.part.map({"F": 0, "A": 1}),
    )
    keys = ["score", "majority_r", "authors_r", *side.columns]
    table = table.sort_values(["part_rank", *keys], ascending=[True] + [False] * len(keys), kind="stable")
    table = table.reset_index(drop=True)
    run = ((table.cls != table.cls.shift()) | (table.part != table.part.shift())).cumsum() - 1
    x = np.arange(len(table)) + PART_GAP * table.part_rank + RUN_GAP * (run - table.part_rank)
    return table.assign(run=run, x=x)


def agreement(table: pd.DataFrame) -> dict[str, tuple[int, int]]:
    """Return per judge the pairs it agrees with the authors' majority on, of those where its two orders agree."""
    sure = {judge: table[judge].isin(["C", "R"]) for judge in config.JUDGES}
    return {judge: (int((table[judge] == table.majority)[s].sum()), int(s.sum())) for judge, s in sure.items()}


def draw_cells(ax: Axes, table: pd.DataFrame) -> None:
    """Draw a cell per pair and row in its verdict's colour, and a white dot where a judge differs from the majority."""
    for row, y in ROWS.items():
        breaks = (table[row] != table[row].shift()) | (table.run != table.run.shift())
        runs = table.groupby(breaks.cumsum()).agg(start=("x", "min"), width=("x", "size"), vote=(row, "first"))
        spans = list(zip(runs.start - 0.5, runs.width, strict=True))  # one box per run, so no viewer draws seams
        ax.broken_barh(spans, (y - 0.43, 0.86), facecolors=runs.vote.map(FILL).tolist(), linewidth=0)
    for judge in config.JUDGES:
        differs = table[judge].isin(["C", "R"]) & (table[judge] != table.majority)
        ax.plot(
            table.x[differs], np.full(differs.sum(), ROWS[judge]), "o", color="white", markersize=2.2, markeredgewidth=0
        )
    for _, block in table[table.part == "F"].groupby("majority"):
        ax.text(block.x.mean(), ROWS["majority"], f"{len(block)}", ha="center", va="center", color="white")


def draw_parts(ax: Axes, table: pd.DataFrame) -> None:
    """Bracket each part above the matrix, and name each run's class below it over a rule in the class's colour."""
    for part, name in PARTS.items():
        x = table.x[table.part == part]
        lo, hi = x.min() - 0.4, x.max() + 0.4
        ax.plot([lo, lo, hi, hi], [-0.6, -0.85, -0.85, -0.6], color=style.INK, linewidth=0.6, clip_on=False)
        ax.text((lo + hi) / 2, -1.05, f"{name} ({len(x)})", ha="center", va="bottom", clip_on=False)
    y = ROWS["llama"] + 0.85
    runs = table.groupby("run").agg(lo=("x", "min"), hi=("x", "max"), cls=("cls", "first"), part=("part", "first"))
    for (_, run), line in zip(runs.iterrows(), runs.groupby("part").cumcount() % 2, strict=True):
        _, color, short = votes.CLASSES[run.cls]
        ax.plot([run.lo - 0.5, run.hi + 0.5], [y, y], color=color, linewidth=2.5, clip_on=False, solid_capstyle="butt")
        # Alternate lines, so the names of narrow neighbouring runs do not overlap.
        ax.text((run.lo + run.hi) / 2, y + 0.35 + 0.6 * line, short, ha="center", va="top", fontsize=7)
    ax.text(table.x.mean(), y + 1.9, "The pair’s class from the three AI judges", ha="center", va="top")


def draw_margin(side: Axes, table: pd.DataFrame) -> None:
    """Write, in the margin axes, the authors' agreement with each other and each judge's with their majority."""
    authors = reliability.fleiss_kappa(reliability.count_matrix(table[list(AUTHORS)], ["C", "R"]))
    side.plot([0, 0.04, 0.04, 0], [-0.3, -0.3, 2.3, 2.3], color=style.INK, linewidth=0.6)
    side.text(0.1, 0.65, f"agree with each\nother {100 * authors['observed']:.0f}%", va="center")
    side.text(0.1, 1.95, f"Fleiss κ {authors['value']:.2f}", va="center", color=style.MUTED, fontsize=7)
    side.text(0, ROWS["claude"] - 1.15, "agrees with the majority", va="center", color=style.MUTED, fontsize=7)
    for x, label, rows in ((0, "all 100", table), (0.55, "Part A", table[table.part == "A"])):
        side.text(x, ROWS["claude"] - 0.62, label, va="center", color=style.MUTED, fontsize=7)
        for judge, (k, n) in agreement(rows).items():
            side.text(x, ROWS[judge], f"{100 * k / n:.0f}%", va="center")
            side.text(x + 0.25, ROWS[judge], f"{k}/{n}", va="center", color=style.MUTED, fontsize=7)
    side.set_xlim(0, 1)
    side.axis("off")


def draw(table: pd.DataFrame) -> Figure:
    """Return the vote matrix of the audited pairs, its agreement margin and its key."""
    fig = style.figure(2.5)
    ax, side = fig.subplots(1, 2, width_ratios=[1, 0.32], sharey=True)
    draw_cells(ax, table)
    draw_parts(ax, table)
    draw_margin(side, table)
    ax.set_xlim(table.x.min() - 0.6, table.x.max() + 0.6)
    ax.set_ylim(ROWS["llama"] + 0.5, -0.5)
    names = {**AUTHORS, "majority": "Authors’ majority", **JUDGES}
    ax.set_yticks(list(ROWS.values()), [names[row] for row in ROWS])
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    shown = [v for v in KEY if table[list(ROWS)].eq(v).any().any()]
    dot = Line2D([], [], marker="o", linestyle="", color="white", markersize=2.6, markeredgewidth=0)
    handles = [*(Patch(color=FILL[v]) for v in shown), (Patch(color=style.MUTED), dot)]
    labels = [*(KEY[v] for v in shown), "judge differs from the majority"]
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), handlelength=0.9, columnspacing=1.4)
    return fig


def figure() -> bytes:
    """Return the figure as PDF bytes, drawn from the pinned audit and per-pair panel tables."""
    pairs = pd.read_parquet(audit_dpo.config.INPUTS["panel_pairs"].path)
    audit = pd.read_parquet(audit_dpo.config.INPUTS["panel_audit"].path)
    return style.pdf(lambda: draw(audited(audit, pairs)))


def main() -> None:
    """Write the figure to results/."""
    OUT.write_bytes(figure())
    logger.info("wrote %s", OUT)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
