"""Draw the study overview, data to benchmarks in one flow, its counts read from results/: figure_overview.pdf and .svg."""

import dataclasses
import itertools
import json
import logging
from pathlib import Path

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

import audit_dpo.config
import audit_dpo.eval.config
import audit_dpo.log
import audit_dpo.panel.config
from audit_dpo.analysis import composition
from audit_dpo.eval import score
from audit_dpo.figures import eval_table, style
from audit_dpo.length import difficulty

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_overview.pdf"
SVG = audit_dpo.config.RESULTS / "figure_overview.svg"  # the README's copy: GitHub shows no PDF inside a page
W, H = style.WIDTH, 1.5  # inches; the axes span the figure, so one data unit is one inch
TOP = H - 0.22  # the band's top edge, under the stage names
BAND = 0.84  # the band's height, the training-set chips'
MID = TOP - BAND / 2  # every arrow runs along this line
DETAIL = TOP - BAND - 0.05  # the top of the first line of text under the band
CHIP, SMALL, BODY = 6, 6.5, 7  # font sizes
E20, H50 = audit_dpo.config.E20, audit_dpo.config.H50
# Each stage's name, left edge and width in inches, spaced so the text under neighbouring stages never meets.
STAGES = {
    "data": ("Data", 0.17, 0.40),
    "panel": ("AI judges", 0.70, 1.12),
    "verdicts": ("Verdicts", 1.93, 0.50),
    "audit": ("Human audit", 2.66, 0.36),
    "sets": ("Training sets", 3.14, 0.98),
    "models": ("Models", 4.23, 0.58),
    "eval": ("Eval", 4.92, 0.56),
}
PREFERENCES = ("A≻B", "B≻A")  # each rater's forced choice between the two answers, as in the lectures
# Bottom to top: Reversed at the bottom, where the flips leave the bar for Audit DPO.
CLASSES = {"Reversed": style.REVERSED, "Contested": style.CONTESTED, "Confirmed": style.CONFIRMED}


@dataclasses.dataclass(frozen=True)
class Counts:
    """The numbers and keys the overview shows, read from the results files and the config."""

    pairs: int
    e20: int
    h50: int
    shares: dict[str, float]
    audit: dict[str, int]
    panel: list[str]  # the panel's judges
    sets: pd.DataFrame  # each training set's pairs and flips, by method in display order
    models: list[str]  # the base models, each trained with every run of the study's final design
    arms: list[str]  # those runs: SFT, then each method, judged yet or not
    judges: list[str]  # the benchmark judges, the main one first


def read_counts() -> Counts:
    """Return the overview's numbers and judges from the results files, its models and their runs from the config."""
    results = audit_dpo.config.RESULTS
    summary = json.loads((results / "panel_summary.json").read_text(encoding="utf-8"))
    slices, h50 = summary["q1"]["slices"], summary["q1"]["slices"][H50]["all"]
    sets = pd.read_csv(composition.OUT).set_index("method")
    runs = eval_table.judged(pd.read_csv(score.OUT))
    return Counts(
        pairs=json.loads(difficulty.OUT.read_text(encoding="utf-8"))["uf_n"],
        e20=slices[E20]["all"]["pairs"],
        h50=h50["pairs"],
        shares={name: h50["Contested or Missing" if name == "Contested" else name]["p"] for name in CLASSES},
        audit=json.loads((results / "panel_audit.json").read_text(encoding="utf-8"))["pairs_by_part"],
        panel=style.ordered([row["judge"] for row in summary["job_counts"]], audit_dpo.panel.config.JUDGE_NAMES),
        sets=sets.loc[style.ordered(sets.index, audit_dpo.config.ARM_NAMES)],
        models=style.ordered(audit_dpo.config.MODEL_ARMS, audit_dpo.config.MODEL_NAMES),
        arms=style.ordered(set(itertools.chain(*audit_dpo.config.MODEL_ARMS.values())), audit_dpo.config.ARM_NAMES),
        judges=style.ordered(runs.judge, audit_dpo.eval.config.JUDGE_NAMES),
    )


def chips(methods: list[str]) -> tuple[dict[str, float], float]:
    """Return each training set's chip centre, spread over the band, and the chips' height."""
    step = min(0.145, (BAND + 0.04) / len(methods))
    top = MID + (len(methods) - 1) * step / 2
    return {method: top - i * step for i, method in enumerate(methods)}, 0.9 * step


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
    style.box(ax, x, top - h, w, h)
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
    h = 0.14 + 0.12 * len(names)
    style.box(ax, x, MID - h / 2, w, h)
    columns = [x + w - 0.26, x + w - 0.08]
    for column, preference in zip(columns, PREFERENCES, strict=True):
        ax.text(column, MID + h / 2 - 0.05, preference, ha="center", va="top", fontsize=5, color=style.MUTED)
    for i, (name, choice) in enumerate(zip(names, choices, strict=True)):
        y = MID + h / 2 - 0.21 - i * 0.12
        ax.text(x + 0.05, y, name, ha="left", va="center", fontsize=6)
        for c, column in enumerate(columns):
            ax.add_patch(Circle((column, y), 0.03, facecolor="white", edgecolor=style.INK, linewidth=0.6))
            if c == choice:
                ax.add_patch(Circle((column, y), 0.016, facecolor=style.INK, linewidth=0))


def draw_panel(ax: Axes, counts: Counts) -> None:
    """Draw the AI judges, each choosing between the two answers, asked in both orders."""
    names = [audit_dpo.panel.config.JUDGE_NAMES[judge] for judge in counts.panel]
    raters(ax, "panel", names, [0] * (len(names) - 1) + [1])  # an example of choices
    orders = len(audit_dpo.panel.config.ORDERS)
    label(ax, "panel", [f"{counts.e20 + counts.h50:,} pairs", f"{len(names)} judges × {orders} orders"])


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


def set_lines(sets: pd.DataFrame) -> list[str]:
    """Return the lines under the training sets: the flips, then the range of their sizes."""
    pairs, flipped = sets.pairs, sorted(set(sets.flipped[sets.flipped > 0]))
    # The flips first, so that the widest line sits under the audit's narrow second line.
    return [f"flipped: {', '.join(f'{n:,}' for n in flipped)}", f"{pairs.min():,}–{pairs.max():,} pairs"]


def draw_sets(ax: Axes, counts: Counts) -> None:
    """Draw each training set as a chip in its method's colour, and their sizes."""
    _, x, w = STAGES["sets"]
    centres, h = chips(list(counts.sets.index))
    for method, y in centres.items():
        color = style.COLORS[method]
        style.box(ax, x, y - h / 2, w, h, edgecolor=color, linewidth=0.8, facecolor=style.tint(color, 0.2))
        ax.text(x + w / 2, y, audit_dpo.config.ARM_NAMES[method], ha="center", va="center", fontsize=CHIP)
    label(ax, "sets", set_lines(counts.sets), (style.REVERSED, style.INK))


def draw_models(ax: Axes, counts: Counts) -> None:
    """Draw the base models, each trained once per method: a square per run in its method's colour."""
    _, x, w = STAGES["models"]
    rows = 0.11  # the distance between two models' rows
    h = 0.34 + rows * (len(counts.models) - 1)
    style.box(ax, x, MID - h / 2, w, h)
    ax.text(x + w / 2, MID + h / 2 - 0.06, "Qwen3 Base", ha="center", va="top", fontsize=SMALL, color=style.MUTED)
    pitch = (w - 0.285) / (len(counts.arms) + 0.2)
    for i, model in enumerate(counts.models):
        y = MID + h / 2 - 0.24 - i * rows
        ax.text(x + 0.05, y, audit_dpo.config.MODEL_NAMES[model][1], ha="left", va="center", fontsize=BODY)
        for j, arm in enumerate(counts.arms):  # SFT, then each DPO method, a little apart
            size = 0.8 * pitch
            left = x + 0.25 + (j + 0.4 * (j > 0)) * pitch
            ax.add_patch(Rectangle((left, y - size / 2), size, size, facecolor=style.COLORS[arm], linewidth=0))
    label(ax, "models", ["SFT: UltraChat", "then DPO"])


def draw_eval(ax: Axes, counts: Counts) -> None:
    """Draw each benchmark with its score; under them, the judges, the main one first, by its full name."""
    _, x, w = STAGES["eval"]
    benchmarks = audit_dpo.eval.config.BENCHMARK_NAMES
    h, gap = 0.24, 0.06
    top = MID + (len(benchmarks) * (h + gap) - gap) / 2
    for i, (name, unit) in enumerate(benchmarks.values()):
        y = top - h - i * (h + gap)
        style.box(ax, x, y, w, h)
        ax.text(x + w / 2, y + h * 0.66, name, ha="center", va="center", fontsize=BODY)
        ax.text(x + w / 2, y + h * 0.3, unit, ha="center", va="center", fontsize=SMALL, color=style.MUTED)
    names = audit_dpo.eval.config.JUDGE_NAMES
    main, *others = counts.judges
    label(
        ax, "eval", judge_lines([names[main][0], *(names[judge][1] for judge in others)])
    )  # the others' short names fit


def judge_lines(names: list[str]) -> list[str]:
    """Return the lines under the benchmarks: "judges:", the main judge, then the others two a line, to fit the band."""
    lines = [names[0], *(", ".join(names[i : i + 2]) for i in range(1, len(names), 2))]
    return ["judges:", *(f"{line}," for line in lines[:-1]), lines[-1]]


def draw_flow(ax: Axes, counts: Counts) -> None:
    """Join the stages along the middle line; the flips pass under the audit, straight to each set that swaps them."""
    for (name, x0, w0), (_, x1, _) in itertools.pairwise(STAGES.values()):
        if name in ("Verdicts", "Human audit"):
            continue
        centre = (x0 + w0 + x1) / 2
        style.arrow(ax, (centre - 0.045, MID), (centre + 0.045, MID))
    _, vx, vw = STAGES["verdicts"]
    _, ax0, aw = STAGES["audit"]
    _, sx, _ = STAGES["sets"]
    start = vx + vw + 0.12  # past the verdicts' labels
    centre = (start + ax0) / 2
    style.arrow(ax, (centre - 0.045, MID), (centre + 0.045, MID))  # like every other step; the audit checks the flips
    centres, _ = chips(list(counts.sets.index))
    targets = [centres[method] for method in counts.sets.index[counts.sets.flipped > 0]]
    low = MID - 0.445  # under the verdicts' labels and the audit box
    route = [(vx + 0.075, MID - 0.38), (vx + 0.075, low), (sx - 0.07, low), (sx - 0.07, max(targets))]
    ax.plot(*zip(*route, strict=True), color=style.REVERSED, linewidth=0.6)
    for y in targets:
        style.arrow(ax, (sx - 0.07, y), (sx - 0.005, y), color=style.REVERSED)


def draw_audit(ax: Axes, counts: Counts) -> None:
    """Draw the three authors who label the audit pairs blind, as three small figures."""
    _, x, w = STAGES["audit"]
    authors = len(audit_dpo.panel.config.AUTHORS)
    for i in range(authors):
        cx = x + w * (i + 0.5) / authors
        ax.add_patch(Circle((cx, MID + 0.07), 0.04, facecolor=style.MUTED, linewidth=0))
        body = FancyBboxPatch((cx - 0.055, MID - 0.13), 0.11, 0.15, boxstyle="round,pad=0,rounding_size=0.045")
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
    draw_models(ax, counts)
    draw_eval(ax, counts)
    draw_flow(ax, counts)
    return fig


def figures() -> dict[Path, bytes]:
    """Return the figure as PDF bytes, and as SVG bytes for the README, by its path, drawn from the results files."""
    counts = read_counts()
    return {OUT: style.pdf(lambda: draw(counts)), SVG: style.svg(lambda: draw(counts))}


def main() -> None:
    """Write the figure to results/."""
    for path, data in figures().items():
        path.write_bytes(data)
        logger.info("wrote %s", path)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
