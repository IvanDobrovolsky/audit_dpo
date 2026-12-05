"""Draw the study overview, data to benchmarks in one flow, every count read from results/: results/figure_overview.pdf."""

import dataclasses
import itertools
import json
import logging
from pathlib import Path

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

import audit_dpo.config
import audit_dpo.log
import audit_dpo.panel.config
from audit_dpo.figures import style

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_overview.pdf"
W, H = style.WIDTH, 1.5  # inches; the axes span the figure, so one data unit is one inch
TOP = H - 0.22  # the band's top edge, under the stage names
BAND = 0.84  # the band's height, the training-set chips'
MID = TOP - BAND / 2  # every arrow runs along this line
DETAIL = TOP - BAND - 0.05  # the top of the first line of text under the band
EDGE = "#BDBDBD"  # box outlines
SMALL, BODY = 6.5, 7  # font sizes
E20, H50 = audit_dpo.config.E20, audit_dpo.config.H50
# Each stage's name, left edge and width in inches, spaced so the text under neighbouring stages never meets.
STAGES = {
    "data": ("Data", 0.17, 0.40),
    "panel": ("AI judges", 0.76, 1.10),
    "verdicts": ("Verdicts", 1.97, 0.52),
    "audit": ("Human audit", 2.70, 0.42),
    "sets": ("Training sets", 3.38, 0.74),
    "models": ("Models", 4.23, 0.54),
    "eval": ("Eval", 4.89, 0.54),
}
JUDGE_NAMES = {"claude": "Claude Haiku 5.5", "gemini": "Gemini 3.1 Flash-Lite", "llama": "Llama 3.3 70B"}
PREFERENCES = ("A≻B", "B≻A")  # each rater's forced choice between the two answers, as in the lectures
# Bottom to top: Reversed at the bottom, where the flips leave the bar for Audit DPO.
CLASSES = {"Reversed": style.REVERSED, "Contested": style.CONTESTED, "Confirmed": style.CONFIRMED}


@dataclasses.dataclass(frozen=True)
class Counts:
    """The numbers the overview shows, each read from a result file or the config."""

    pairs: int
    half: int
    e20: int
    h50: int
    shares: dict[str, float]
    flipped: int
    audit: dict[str, int]


def read_counts() -> Counts:
    """Return the overview's numbers from the panel summary, the audit and the training sets' composition."""
    results = audit_dpo.config.RESULTS
    slices = json.loads((results / "panel_summary.json").read_text())["q1"]["slices"]
    sets = pd.read_csv(results / "analysis_composition.csv").set_index("method")
    h50 = slices[H50]["all"]
    return Counts(
        pairs=int(sets.loc["full_dpo", "pairs"]),
        half=int(sets.loc["selective_dpo", "pairs"]),
        e20=slices[E20]["all"]["pairs"],
        h50=h50["pairs"],
        shares={name: h50["Contested or Missing" if name == "Contested" else name]["p"] for name in CLASSES},
        flipped=int(sets.loc[audit_dpo.config.FLIPPED, "flipped"]),
        audit=json.loads((results / "panel_audit.json").read_text())["pairs_by_part"],
    )


def tint(color: str, amount: float) -> tuple[float, ...]:
    """Return a colour mixed with white, amount being the colour's share."""
    return tuple(amount * c + 1 - amount for c in to_rgb(color))


def box(ax: Axes, x: float, y: float, w: float, h: float, **props: str | float | tuple) -> None:
    """Draw a rounded box with its lower left corner at x, y."""
    props = {"facecolor": "white", "edgecolor": EDGE, "linewidth": 0.6} | props
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.035", **props))


def arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], **props: str | float | tuple) -> None:
    """Draw a thin arrow from start to end."""
    props = {"arrowstyle": "-|>", "mutation_scale": 6, "linewidth": 0.6, "color": style.INK} | props
    ax.add_patch(FancyArrowPatch(start, end, shrinkA=0, shrinkB=0, **props))


def label(ax: Axes, stage: str, lines: list[str], colors: tuple[str, ...] = ()) -> None:
    """Write a stage's name above the band and its lines of detail under it."""
    name, x, w = STAGES[stage]
    ax.text(x + w / 2, H - 0.05, name, ha="center", va="top", fontsize=8, fontweight="bold")
    for i, line in enumerate(lines):
        color = colors[i] if i < len(colors) else style.INK
        ax.text(x + w / 2, DETAIL - 0.11 * i, line, ha="center", va="top", fontsize=SMALL, color=color)


def draw_data(ax: Axes, counts: Counts) -> None:
    """Draw the pairs as a sheet in Selective DPO's order, easy at the top, its judged slices and cut beside it."""
    _, x, _ = STAGES["data"]
    w, h, rows = 0.26, 0.66, 12
    top, pitch = MID + h / 2, h / rows
    shade = LinearSegmentedColormap.from_list("difficulty", ["#EDEDED", "#6E6E6E"])
    box(ax, x, top - h, w, h)
    cell = (w - 0.08) / 2
    for i in range(rows):  # each row a pair, the chosen and the rejected answer, darker as it gets more difficult
        y = top - (i + 1) * pitch + 0.012
        for j in range(2):
            ax.add_patch(
                Rectangle(
                    (x + 0.03 + j * (cell + 0.02), y), cell, pitch - 0.024, linewidth=0, facecolor=shade(i / (rows - 1))
                )
            )
    cut = top - h * (1 - counts.h50 / counts.pairs)
    ax.plot([x - 0.02, x + w + 0.02], [cut, cut], color=style.INK, linewidth=0.6, linestyle=(0, (2, 1.5)))
    for y0, y1, text in [(top, cut, "kept"), (cut, top - h, "dropped")]:
        ax.text(x - 0.035, (y0 + y1) / 2, text, ha="right", va="center", rotation=90, fontsize=6, color=style.MUTED)
    for y0, y1, name in [(top, top - h * counts.e20 / counts.pairs, E20), (cut, top - h, H50)]:
        side = x + w + 0.04
        ax.plot([side - 0.025, side, side, side - 0.025], [y0, y0, y1, y1], color=style.INK, linewidth=0.5)
        ax.text(side + 0.02, (y0 + y1) / 2, name, ha="left", va="center", fontsize=SMALL)
    label(ax, "data", ["UltraFeedback", f"{counts.pairs:,} pairs", "Selective DPO loss"])


def raters(ax: Axes, stage: str, names: list[str], choices: list[int]) -> None:
    """Draw a box of raters, each choosing one answer of two: a checked radio button under A ≻ B or B ≻ A."""
    _, x, w = STAGES[stage]
    h = 0.5
    box(ax, x, MID - h / 2, w, h)
    columns = [x + w - 0.26, x + w - 0.08]
    for column, preference in zip(columns, PREFERENCES, strict=True):
        ax.text(column, MID + h / 2 - 0.05, preference, ha="center", va="top", fontsize=5, color=style.MUTED)
    for i, (name, choice) in enumerate(zip(names, choices, strict=True)):
        y = MID + 0.04 - i * 0.12
        ax.text(x + 0.05, y, name, ha="left", va="center", fontsize=6)
        for c, column in enumerate(columns):
            ax.add_patch(Circle((column, y), 0.03, facecolor="white", edgecolor=style.INK, linewidth=0.6))
            if c == choice:
                ax.add_patch(Circle((column, y), 0.016, facecolor=style.INK, linewidth=0))


def draw_panel(ax: Axes, counts: Counts) -> None:
    """Draw the three AI judges, each choosing between the two answers, asked in both orders."""
    names = [JUDGE_NAMES[judge] for judge in audit_dpo.panel.config.JUDGES]
    raters(ax, "panel", names, [0, 0, 1])  # an example of choices
    judges, orders = len(audit_dpo.panel.config.JUDGES), len(audit_dpo.panel.config.ORDERS)
    label(ax, "panel", [f"{counts.e20 + counts.h50:,} pairs", f"{judges} judges × {orders} orders"])


def draw_verdicts(ax: Axes, counts: Counts) -> None:
    """Draw H50's verdict classes as a stacked bar, each named with its share."""
    _, x, w = STAGES["verdicts"]
    h, bar = 0.76, 0.15
    bottom = MID - h / 2
    for name, color in CLASSES.items():
        share = counts.shares[name]
        ax.add_patch(Rectangle((x, bottom), bar, h * share, facecolor=color, linewidth=0))
        y = bottom + h * share / 2
        ink = style.INK if name == "Contested" else color
        ax.text(x + bar + 0.05, y + 0.045, name, ha="left", va="center", fontsize=BODY, color=ink)
        ax.text(x + bar + 0.05, y - 0.055, f"{100 * share:.1f}%", ha="left", va="center", fontsize=SMALL)
        bottom += h * share
    label(ax, "verdicts", [])
    ax.text(x + bar / 2, DETAIL, H50, ha="center", va="top", fontsize=SMALL)


def draw_sets(ax: Axes, counts: Counts) -> None:
    """Draw the six training sets as chips in their methods' colours."""
    _, x, w = STAGES["sets"]
    h, step = 0.115, 0.145
    top = MID + (len(audit_dpo.config.METHODS) - 1) * step / 2
    for i, method in enumerate(audit_dpo.config.METHODS):
        color = style.COLORS[method]
        box(ax, x, top - i * step - h / 2, w, h, facecolor=tint(color, 0.2), edgecolor=color, linewidth=0.8)
        ax.text(x + w / 2, top - i * step, style.LABELS[method], ha="center", va="center", fontsize=BODY)
    lines = [f"Full, Audit: {counts.pairs:,}", f"others: {counts.half:,}", f"flipped: {counts.flipped:,}"]
    label(ax, "sets", lines, (style.INK, style.INK, style.REVERSED))


def draw_models(ax: Axes) -> None:
    """Draw the two base models, each trained once per method: a square per model in its method's colour."""
    _, x, w = STAGES["models"]
    h = 0.5
    box(ax, x, MID - h / 2, w, h)
    ax.text(x + w / 2, MID + h / 2 - 0.06, "Qwen3 Base", ha="center", va="top", fontsize=SMALL, color=style.MUTED)
    for i, model in enumerate(audit_dpo.config.TRAINED_MODELS):
        y = MID - 0.01 - i * 0.15
        size = style.MODELS[model][0].removeprefix("Qwen3-")
        ax.text(x + 0.05, y, size, ha="left", va="center", fontsize=BODY)
        for j, arm in enumerate(audit_dpo.config.ARMS):  # SFT, then each DPO method, a little apart
            left = x + 0.25 + j * 0.039 + 0.012 * (j > 0)
            ax.add_patch(Rectangle((left, y - 0.016), 0.032, 0.032, facecolor=style.COLORS[arm], linewidth=0))
    label(ax, "models", ["SFT: UltraChat", "then DPO"])


def draw_eval(ax: Axes) -> None:
    """Draw the two benchmarks, each with its score, and their two judges under them."""
    _, x, w = STAGES["eval"]
    h, gap = 0.28, 0.08
    for i, (name, score) in enumerate([("AlpacaEval 2", "LC win rate"), ("MT-Bench", "score 1–10")]):
        y = MID + gap / 2 - i * (h + gap)
        box(ax, x, y, w, h)
        ax.text(x + w / 2, y + h * 0.64, name, ha="center", va="center", fontsize=BODY)
        ax.text(x + w / 2, y + h * 0.3, score, ha="center", va="center", fontsize=SMALL, color=style.MUTED)
    judges = list(style.JUDGES.values())
    label(ax, "eval", [f"judges: {judges[0]},", judges[1]])


def draw_flow(ax: Axes) -> None:
    """Join the stages along the middle line; the flips pass under the audit, straight to Audit DPO."""
    for (name, x0, w0), (_, x1, _) in itertools.pairwise(STAGES.values()):
        if name in ("Verdicts", "Human audit"):
            continue
        centre = (x0 + w0 + x1) / 2
        arrow(ax, (centre - 0.045, MID), (centre + 0.045, MID))
    _, vx, vw = STAGES["verdicts"]
    _, ax0, aw = STAGES["audit"]
    _, sx, _ = STAGES["sets"]
    start = vx + vw + 0.12  # past the verdicts' labels
    centre = (start + ax0) / 2
    arrow(ax, (centre - 0.045, MID), (centre + 0.045, MID))  # like every other step; the audit checks the flips
    methods = list(audit_dpo.config.METHODS)
    chip = MID + (len(methods) - 1) * 0.145 / 2 - methods.index(audit_dpo.config.FLIPPED) * 0.145
    low = MID - 0.445  # under the verdicts' labels and the audit box
    route = [(vx + 0.075, MID - 0.38), (vx + 0.075, low), (sx - 0.07, low), (sx - 0.07, chip)]
    ax.plot(*zip(*route, strict=True), color=style.REVERSED, linewidth=0.6)
    arrow(ax, (sx - 0.07, chip), (sx - 0.005, chip), color=style.REVERSED)


def draw_audit(ax: Axes, counts: Counts) -> None:
    """Draw the three authors who label the audit pairs blind, as three small figures."""
    _, x, w = STAGES["audit"]
    authors = len(audit_dpo.panel.config.AUTHORS)
    for i in range(authors):
        cx = x + w * (i + 0.5) / authors
        ax.add_patch(Circle((cx, MID + 0.07), 0.045, facecolor=style.MUTED, linewidth=0))
        body = FancyBboxPatch((cx - 0.065, MID - 0.13), 0.13, 0.15, boxstyle="round,pad=0,rounding_size=0.05")
        body.set(facecolor=style.MUTED, linewidth=0)
        ax.add_patch(body)
    parts = counts.audit
    label(ax, "audit", [f"{authors} authors, {sum(parts.values())} pairs", "active PPI", "reliability"])


def draw(counts: Counts) -> Figure:
    """Return the overview: one band of stages from the data to the benchmarks, with the audit branching below."""
    fig = style.figure(H)
    fig.set_layout_engine("none")  # one axes spans the figure, placed by hand
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    draw_data(ax, counts)
    draw_panel(ax, counts)
    draw_verdicts(ax, counts)
    draw_audit(ax, counts)
    draw_sets(ax, counts)
    draw_models(ax)
    draw_eval(ax)
    draw_flow(ax)
    return fig


def figures() -> dict[Path, bytes]:
    """Return the figure as PDF bytes by its path, drawn from the results files."""
    counts = read_counts()
    return {OUT: style.pdf(lambda: draw(counts))}


def main() -> None:
    """Write the figure to results/."""
    for path, data in figures().items():
        path.write_bytes(data)
        logger.info("wrote %s", path)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
