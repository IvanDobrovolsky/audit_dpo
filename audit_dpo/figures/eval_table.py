"""Draw the benchmark tables, one block per model size, scores coloured by their gap to Full DPO: results/figure_eval.pdf."""

import logging
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

import audit_dpo.config
import audit_dpo.log
from audit_dpo.eval import score
from audit_dpo.figures import style

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_eval.pdf"
BENCHMARKS = {  # the benchmark, its score column, decimals and score; AlpacaEval 2's headline is its LC win rate
    "AlpacaEval 2": ("ae_lc_win_rate", 1, "LC win rate (%)"),
    "MT-Bench": ("mt_average", 2, "score (1–10)"),
}
JUDGES = {"gpt-4o": "GPT-4o", "deepseek-v3.1": "DeepSeek"}
REFERENCE = "full_dpo"
# ColorBrewer's brown-blue, colour-blind safe: brown below Full DPO, blue above.
GAPS = LinearSegmentedColormap.from_list(
    "gap", ["#8C510A", "#D8B365", "#F6E8C3", "#FFFFFF", "#D1E5F0", "#67A9CF", "#2166AC"]
)
COLUMNS = len(BENCHMARKS) * len(JUDGES)  # cells per model size
GAP = 0.4  # cell widths between the two sizes' blocks
LABELS = -1.9  # where the run names' column starts, in cell widths left of the first cell


def gaps(runs: pd.DataFrame) -> pd.DataFrame:
    """Return one model size's scores, a row per run and a column per benchmark and judge, and their gaps to Full DPO."""
    wide = runs.pivot(index="arm", columns="judge", values=[column for column, _, _ in BENCHMARKS.values()])
    wide = wide.reindex(list(style.LABELS))  # the planned arms only
    return wide, wide - wide.loc[REFERENCE]


def luminance(color: tuple[float, ...]) -> float:
    """Return a colour's relative luminance, 0 black to 1 white (sRGB weights)."""
    red, green, blue = color[:3]
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def draw_cells(ax: Axes, values: pd.DataFrame, gap: pd.DataFrame, left: float) -> None:
    """Draw one size's cells in their gap's colour, scaled per benchmark to its largest gap among the DPO methods."""
    for c, ((column, decimals, _), judge) in enumerate((b, j) for b in BENCHMARKS.values() for j in JUDGES):
        span = float(gap[column].drop("sft").abs().max(axis=None))  # both judges share their benchmark's scale
        norm = TwoSlopeNorm(vcenter=0, vmin=-span, vmax=span)
        for r, arm in enumerate(values.index):
            share = float(norm(gap.loc[arm, (column, judge)]))
            cell = Rectangle((left + c, -r - 1), 1, 1, facecolor=GAPS(share), edgecolor="white", linewidth=1)
            ax.add_patch(cell)
            ink = "white" if luminance(GAPS(share)) < 0.45 else style.INK  # dark ink on light cells
            value = values.loc[arm, (column, judge)]
            best = "bold" if value == values[(column, judge)].max() else "normal"  # each column's highest score
            text = f"{Decimal(str(float(value))).quantize(Decimal(10) ** -decimals, rounding=ROUND_HALF_UP)}"  # 6.925 -> 6.93
            ax.text(left + c + 0.5, -r - 0.5, text, ha="center", va="center", color=ink, fontsize=7, fontweight=best)


def draw_header(ax: Axes, left: float, model: str, rows: int) -> None:
    """Write one size's name, its benchmarks and judges over its columns, and separate its benchmarks."""
    ax.text(left + COLUMNS / 2, 2.85, style.MODELS[model][0], ha="center", va="center", fontweight="bold")
    ax.plot([left + 0.1, left + COLUMNS - 0.1], [2.55, 2.55], color=style.INK, linewidth=0.6)
    for b, (name, (_, _, unit)) in enumerate(BENCHMARKS.items()):
        ax.text(left + 2 * b + 1, 2.05, name, ha="center", va="center", fontsize=7.5)
        ax.text(left + 2 * b + 1, 1.35, unit, ha="center", va="center", fontsize=6, color=style.MUTED)
        for j, judge in enumerate(JUDGES.values()):
            ax.text(left + 2 * b + j + 0.5, 0.5, judge, ha="center", va="center", fontsize=6.5)
        if b:
            ax.plot([left + 2 * b, left + 2 * b], [2.4, -rows], color=style.INK, linewidth=0.6)


def draw(results: pd.DataFrame) -> Figure:
    """Return a block per model size side by side, the run names once at the left, and one colour key below."""
    models = [model for model in style.MODELS if model in set(results.model)]
    fig = style.figure(2.5)
    ax = fig.subplots()
    for m, model in enumerate(models):
        values, gap = gaps(results[results.model == model])
        left = m * (COLUMNS + GAP)
        draw_header(ax, left, model, len(values))
        draw_cells(ax, values, gap, left)
    for r, arm in enumerate(values.index):
        ax.text(-0.12, -r - 0.5, style.LABELS[arm], ha="right", va="center", fontsize=7)
    right = len(models) * COLUMNS + (len(models) - 1) * GAP
    ax.plot([LABELS, right], [0.02, 0.02], color=style.INK, linewidth=0.8)
    ax.set_xlim(LABELS, right)
    ax.set_ylim(-len(values), 3.1)
    ax.axis("off")
    key = fig.colorbar(
        ScalarMappable(norm=Normalize(-1, 1), cmap=GAPS), ax=ax, location="bottom", shrink=0.4, aspect=40, pad=0.02
    )
    key.set_ticks([-1, 0, 1], labels=["below Full DPO", "same", "above"])
    key.ax.tick_params(length=0, labelsize=7)
    key.outline.set_visible(False)
    key.solids.set_rasterized(False)  # vector, like every figure: a raster image's bytes differ on Linux
    key.solids.set_edgecolor("face")  # no hairline seams between the vector slices
    return fig


def figures() -> dict[Path, bytes]:
    """Return the figure as PDF bytes by its path, drawn from the benchmark results."""
    results = pd.read_csv(score.OUT)
    return {OUT: style.pdf(lambda: draw(results))}


def main() -> None:
    """Write the figure to results/."""
    for path, data in figures().items():
        path.write_bytes(data)
        logger.info("wrote %s", path)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
