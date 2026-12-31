"""Draw the benchmark tables, one block per model size, scores coloured by their gap to Full DPO: results/figure_eval.pdf."""

import itertools
import logging
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

import audit_dpo.config
import audit_dpo.eval.config
import audit_dpo.log
from audit_dpo.eval import score
from audit_dpo.figures import style

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_eval.pdf"
# The benchmark, its score column, decimals and score; docs_tables writes the same columns at the same decimals.
BENCHMARKS = {  # AlpacaEval 2's headline is its LC win rate
    "AlpacaEval 2": ("ae_lc_win_rate", 1, "LC win rate (%)"),
    "MT-Bench": ("mt_average", 2, "score (1–10)"),
}
REFERENCE = "full_dpo"  # each score is coloured by its gap to this method's, for the same size and judge
# ColorBrewer's brown-blue, colour-blind safe: brown below Full DPO, blue above.
GAPS = LinearSegmentedColormap.from_list(
    "gap", ["#8C510A", "#D8B365", "#F6E8C3", "#FFFFFF", "#D1E5F0", "#67A9CF", "#2166AC"]
)
GAP = 0.4  # cell widths between the sizes' blocks
HEADER = 3.1  # cell heights above the first row: the size, the benchmarks and the judges


def rounded(value: float, decimals: int) -> str:
    """Return a value rounded half up from the digits the results files print, minus as U+2212: 6.925 -> 6.93."""
    digits = Decimal(str(float(value))).quantize(Decimal(10) ** -decimals, rounding=ROUND_HALF_UP)
    return str(digits).replace("-", "−")


def in_use(rows: pd.DataFrame) -> pd.DataFrame:
    """Return the rows of the judges in use: a retired judge's scores stay in results/ but are shown nowhere."""
    return rows[~rows.judge.isin(audit_dpo.eval.config.RETIRED)]


def judged(rows: pd.DataFrame) -> pd.DataFrame:
    """Return the rows to show, a retired judge's left out, if each run was judged in full; stop, naming the others."""
    rows = in_use(rows)
    if not rows.complete.all():
        keys = pd.Index(["model", "seed", "judge", "arm", "baseline"]).intersection(rows.columns)  # name each run
        runs = rows.loc[~rows.complete, keys].drop_duplicates().to_dict("records")
        raise SystemExit(f"not judged in full, so not shown: {runs}")
    return rows


def one_seed(rows: pd.DataFrame) -> pd.DataFrame:
    """Return benchmark rows if each model size has one seed in them; stop on more, as no figure lays several out."""
    seeds = rows.groupby("model").seed.nunique()
    if (seeds > 1).any():
        raise SystemExit(f"the figures draw one seed per size, but the results hold {seeds[seeds > 1].to_dict()} seeds")
    return rows


def gaps(runs: pd.DataFrame, judges: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return one model size's scores, a row per run and a column per benchmark and judge, and their gaps to Full DPO."""
    scores = [column for column, _, _ in BENCHMARKS.values()]
    wide = runs.pivot(index="arm", columns="judge", values=scores)
    arms = style.ordered(runs.arm, audit_dpo.config.ARM_NAMES)
    wide = wide.reindex(index=arms, columns=pd.MultiIndex.from_product([scores, judges]))  # NaN: a judge's missing run
    return wide, wide - wide.loc[REFERENCE]


def row_tops(arms: list[str]) -> dict[str, float]:
    """Return each run's row top in cell heights under the header, the post-hoc runs set a little apart below."""
    return {arm: i + (0.3 if arm in audit_dpo.config.ADDED_BACK else 0) for i, arm in enumerate(arms)}


def luminance(color: tuple[float, ...]) -> float:
    """Return a colour's relative luminance, 0 black to 1 white (sRGB weights)."""
    red, green, blue = color[:3]
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def draw_cells(ax: Axes, values: pd.DataFrame, gap: pd.DataFrame, left: float, tops: dict[str, float]) -> None:
    """Draw one size's cells in their gap's colour, scaled per benchmark to its largest gap among planned methods."""
    methods = gap.index.intersection(list(audit_dpo.config.METHODS))
    planned = values.index.difference(list(audit_dpo.config.ADDED_BACK))  # a post-hoc run sets no scale and no bold
    judges = values.columns.unique(level=1)
    for c, ((column, decimals, _), judge) in enumerate(itertools.product(BENCHMARKS.values(), judges)):
        span = float(gap.loc[methods, column].abs().max(axis=None))  # a benchmark's judges share its scale
        norm = TwoSlopeNorm(vcenter=0, vmin=-span, vmax=span)  # a post-hoc gap beyond it takes the scale's end colour
        best = values.loc[planned, (column, judge)].max()  # each column's highest planned score is bold
        for arm, value in values[(column, judge)].items():
            x, y = left + c + 0.5, -tops[arm] - 0.5
            if np.isnan(value):
                ax.text(x, y, "—", ha="center", va="center", color=style.MUTED, fontsize=7)
                continue
            color = GAPS(float(norm(gap.loc[arm, (column, judge)])))
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=color, edgecolor="white", linewidth=1))
            ink = "white" if luminance(color) < 0.45 else style.INK  # dark ink on light cells
            text = rounded(value, decimals)
            weight = "bold" if value == best and arm in planned else "normal"  # a post-hoc tie stays plain
            ax.text(x, y, text, ha="center", va="center", color=ink, fontsize=7, fontweight=weight)


def draw_header(ax: Axes, left: float, model: str, judges: list[str], bottom: float) -> None:
    """Write one size's name, its benchmarks and judges over its columns, and separate its benchmarks' cells."""
    n = len(judges)
    name = audit_dpo.config.MODEL_NAMES[model][0]
    ax.text(left + n * len(BENCHMARKS) / 2, 2.85, name, ha="center", va="center", fontweight="bold")
    ax.plot([left + 0.1, left + n * len(BENCHMARKS) - 0.1], [2.55, 2.55], color=style.INK, linewidth=0.6)
    for b, (benchmark, (_, _, unit)) in enumerate(BENCHMARKS.items()):
        ax.text(left + n * b + n / 2, 2.05, benchmark, ha="center", va="center", fontsize=7.5)
        ax.text(left + n * b + n / 2, 1.35, unit, ha="center", va="center", fontsize=6, color=style.MUTED)
        for j, judge in enumerate(judges):
            short = audit_dpo.eval.config.JUDGE_NAMES[judge][1]
            ax.text(left + n * b + j + 0.5, 0.5, short, ha="center", va="center", fontsize=6.5)
        if b:  # under the judges' names only: a long name may run past its column
            ax.plot([left + n * b, left + n * b], [0.02, bottom], color=style.INK, linewidth=0.6)


def label_rows(ax: Axes, tops: dict[str, float], bottom: float) -> None:
    """Name each run left of its row, a post-hoc run marked, and explain the mark at the bottom if any run has it."""
    post_hoc = [arm for arm in tops if arm in audit_dpo.config.ADDED_BACK]
    names = {arm: audit_dpo.config.ARM_NAMES[arm] + (style.POST_HOC if arm in post_hoc else "") for arm in tops}
    notes = [f"{style.POST_HOC} post-hoc"] if post_hoc else []
    ax.set_yticks([-top - 0.5 for top in tops.values()] + [bottom + 0.4] * len(notes), [*names.values(), *notes])
    ax.tick_params(axis="y", length=0, labelsize=7)
    for note in ax.get_yticklabels()[len(names) :]:
        note.set(color=style.MUTED, fontsize=6.5)


def draw_key(fig: Figure, ax: Axes) -> None:
    """Add one colour key under the table, from below Full DPO to above it."""
    key = fig.colorbar(
        ScalarMappable(norm=Normalize(-1, 1), cmap=GAPS), ax=ax, location="bottom", shrink=0.4, aspect=40, pad=0.02
    )
    key.set_ticks([-1, 0, 1], labels=[f"below {audit_dpo.config.ARM_NAMES[REFERENCE]}", "same", "above"])
    key.ax.tick_params(length=0, labelsize=7)
    key.outline.set_visible(False)
    key.solids.set_rasterized(False)  # vector, like every figure: a raster image's bytes differ on Linux
    key.solids.set_edgecolor("face")  # no hairline seams between the vector slices


def draw(results: pd.DataFrame) -> Figure:
    """Return a block per model size side by side, each with its own runs, the run names once at the left, and a key."""
    judges = style.ordered(results.judge, audit_dpo.eval.config.JUDGE_NAMES)
    models = style.ordered(results.model, audit_dpo.config.MODEL_NAMES)
    tops = row_tops(style.ordered(results.arm, audit_dpo.config.ARM_NAMES))
    bottom = -max(tops.values()) - (1.8 if set(tops) & set(audit_dpo.config.ADDED_BACK) else 1)  # room for the note
    columns = len(BENCHMARKS) * len(judges)  # cells per model size
    fig = style.figure(0.45 + 0.2 * (HEADER - bottom))
    ax = fig.subplots()
    for m, model in enumerate(models):
        values, gap = gaps(results[results.model == model], judges)
        left = m * (columns + GAP)
        draw_header(ax, left, model, judges, -tops[values.index[-1]] - 1)
        draw_cells(ax, values, gap, left, tops)
    right = len(models) * columns + (len(models) - 1) * GAP
    ax.plot([-0.1, right], [0.02, 0.02], color=style.INK, linewidth=0.8)
    ax.set_xlim(-0.1, right)
    ax.set_ylim(bottom, HEADER)
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    label_rows(ax, tops, bottom)
    draw_key(fig, ax)
    return fig


def figures() -> dict[Path, bytes]:
    """Return the figure as PDF bytes by its path, drawn from the benchmark results."""
    results = one_seed(judged(pd.read_csv(score.OUT)))
    return {OUT: style.pdf(lambda: draw(results))}


def main() -> None:
    """Write the figure to results/."""
    for path, data in figures().items():
        path.write_bytes(data)
        logger.info("wrote %s", path)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
