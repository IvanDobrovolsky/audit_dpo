"""Draw the Metaflow pipeline's steps, the GPU's two in one box, and what runs each: figure_engineering.pdf and .svg."""

import dataclasses
import itertools
import logging
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.textpath import TextToPath

import audit_dpo.config
import audit_dpo.eval.config
import audit_dpo.log
from audit_dpo import openai_api, openrouter
from audit_dpo.figures import style

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_engineering.pdf"
SVG = audit_dpo.config.RESULTS / "figure_engineering.svg"  # the README's copy: GitHub shows no PDF inside a page
MID = 0.445  # every arrow runs along this line, each step's boxes centred on it
NAMES = MID + 0.53  # the top of the steps' names, over the tallest step
FRAME = NAMES + 0.09  # the top edge of the pipeline's frame, its name on it
W, H = style.WIDTH, FRAME + 0.085  # inches; the axes span the figure, so one data unit is one inch
SIDE = 0.07  # between the page's edge and the first or the last step
SMALL, BODY = 6.5, 7  # font sizes
LINE, PAD, GAP = 0.105, 0.08, 0.05  # a line of text in a box, a box's room around its lines, between two boxes
INSET, INNER = 0.045, 0.12  # a machine's room around its steps, and between two of them
CHIP = 0.14  # the room a machine's chip takes before its name
HUB = "#E69F00"  # Okabe and Ito's orange, for both Hugging Face steps
GPU = "#76B900"  # NVIDIA's green, with a chip for NVIDIA's logo, which needs NVIDIA's written permission
PROVIDERS = {openai_api: "OpenAI", openrouter: "OpenRouter"}  # the APIs eval/config.py calls its judges through

Row = tuple[str, float, str]  # a line of text in a box: its text, font size and colour


@dataclasses.dataclass(frozen=True)
class Step:
    """A step of the pipeline: its name, its boxes' rows, its colour, and its width in inches, room for its rows."""

    name: str
    boxes: list[list[Row]]
    color: str
    width: float


@dataclasses.dataclass(frozen=True)
class Machine:
    """Steps that run one after another on one machine, side by side in one box of its colour, under its name."""

    name: str
    steps: list[Step]
    color: str


def judge_rows() -> list[Row]:
    """Return the rows of the judges' box: each API, then each judge in use it serves, the main judge first."""
    config = audit_dpo.eval.config
    judges = style.ordered(set(config.JUDGES) - set(config.RETIRED), config.JUDGE_NAMES)
    rows = []
    for api in dict.fromkeys(config.API[judge] for judge in judges):  # in the order of their first judge
        rows.append((PROVIDERS[api], SMALL, style.MUTED))
        rows += [(config.JUDGE_NAMES[judge][1], BODY, style.INK) for judge in judges if config.API[judge] is api]
    return rows


def pipeline() -> list[Step | Machine]:
    """Return the pipeline's steps, left to right, from audit_dpo's configs where they name what runs."""
    ink, muted = style.INK, style.MUTED
    benchmarks = audit_dpo.eval.config.BENCHMARK_NAMES.values()
    training = Step("Training", [[("PyTorch", BODY, ink), ("SFT, DPO", SMALL, muted)]], GPU, 0.48)
    replies = Step(
        "Replies", [[("Transformers", BODY, ink), (f"{len(benchmarks)} benchmarks", SMALL, muted)]], GPU, 0.62
    )
    analysis = [
        [("bootstrap", BODY, ink), ("readings, figures", SMALL, muted), ("reports", SMALL, muted)],
        [("MLflow", BODY, ink), ("training, eval scores", SMALL, muted)],
    ]
    return [
        Step(
            "Data", [[("Hugging Face", BODY, ink), ("GitHub", BODY, ink), ("pinned inputs", SMALL, muted)]], HUB, 0.68
        ),
        Machine("NVIDIA GPU", [training, replies], GPU),
        Step("Judges", [judge_rows()], "#D55E00", 0.6),
        Step("Scores", [[(name, BODY, ink)] for name, _ in benchmarks], "#0072B2", 0.66),
        Step("Analysis", analysis, "#CC79A7", 0.86),
        Step("Publish", [[("Hugging Face", BODY, ink), (audit_dpo.config.HF_ORG, SMALL, muted)]], HUB, 0.68),
    ]


def span(unit: Step | Machine) -> float:
    """Return a step's width, or a machine's: its steps', with room around and between them."""
    if isinstance(unit, Step):
        return unit.width
    return sum(step.width for step in unit.steps) + INNER * (len(unit.steps) - 1) + 2 * INSET


def stack(step: Step) -> float:
    """Return the height of a step's boxes, one above another."""
    return sum(len(rows) * LINE + PAD for rows in step.boxes) + GAP * (len(step.boxes) - 1)


def width(text: str, size: float) -> float:
    """Return a bold text's width in inches, in the figures' font."""
    w, _, _ = TextToPath().get_text_width_height_descent(text, FontProperties(size=size, weight="bold"), ismath=False)
    return w / 72


def arrow(ax: Axes, x: float) -> None:
    """Draw the arrow centred at x on the middle line, between two steps."""
    style.arrow(ax, (x - 0.04, MID), (x + 0.04, MID))


def draw_step(ax: Axes, x: float, step: Step, title: float, size: float) -> None:
    """Draw a step: its name, its top at title, in the size given, and its boxes one above another around MID."""
    ax.text(x + step.width / 2, title, step.name, ha="center", va="top", fontsize=size, fontweight="bold")
    top = MID + stack(step) / 2
    fill = style.tint(step.color, 0.2)
    for rows in step.boxes:
        h = len(rows) * LINE + PAD
        style.box(ax, x, top - h, step.width, h, edgecolor=step.color, linewidth=0.8, facecolor=fill)
        for i, (text, font, color) in enumerate(rows):
            y = top - h / 2 + ((len(rows) - 1) / 2 - i) * LINE
            ax.text(x + step.width / 2, y, text, ha="center", va="center", fontsize=font, color=color)
        top -= h + GAP


def draw_chip(ax: Axes, x: float, y: float, color: str) -> None:
    """Draw a chip centred at x, y: a rounded square of the colour with a white die and three pins on each side."""
    body, pin = 0.07, 0.016
    corner = (x - body / 2, y - body / 2)
    ax.add_patch(FancyBboxPatch(corner, body, body, boxstyle="round,pad=0,rounding_size=0.01", color=color, lw=0))
    ax.add_patch(Rectangle((x - 0.016, y - 0.016), 0.032, 0.032, facecolor="white", linewidth=0))
    for side, offset in itertools.product((-1, 1), (-0.02, 0, 0.02)):
        edge, tip = side * body / 2, side * (body / 2 + pin)
        ax.plot([x + edge, x + tip], [y + offset] * 2, color=color, linewidth=0.8, solid_capstyle="butt")
        ax.plot([x + offset] * 2, [y + edge, y + tip], color=color, linewidth=0.8, solid_capstyle="butt")


def draw_machine(ax: Axes, x: float, machine: Machine) -> None:
    """Draw a machine: a chip and its name, one box around its steps, and its steps side by side, joined by arrows."""
    tallest = max(map(stack, machine.steps))
    title = MID + tallest / 2 + 0.12  # the top of its steps' names, over their boxes
    bottom = MID - tallest / 2 - INSET
    start = x + (span(machine) - CHIP - width(machine.name, 8)) / 2  # the chip and the name, centred over the box
    draw_chip(ax, start + 0.05, NAMES - 0.052, machine.color)
    ax.text(start + CHIP, NAMES, machine.name, ha="left", va="top", fontsize=8, fontweight="bold")
    fill = style.tint(machine.color, 0.08)
    style.box(
        ax, x, bottom, span(machine), title + INSET - bottom, edgecolor=machine.color, linewidth=0.8, facecolor=fill
    )
    x += INSET
    for i, step in enumerate(machine.steps):
        if i:
            arrow(ax, x - INNER / 2)
        draw_step(ax, x, step, title, 7)
        x += step.width + INNER


def draw_frame(ax: Axes) -> None:
    """Frame the steps as one Metaflow pipeline, its name on the frame's top edge."""
    style.box(ax, 0.02, 0.02, W - 0.04, FRAME - 0.02, edgecolor=style.MUTED, linewidth=0.7)
    cut = {"boxstyle": "square,pad=0.25", "facecolor": "white", "edgecolor": "none"}  # breaks the edge for the name
    ax.text(0.12, FRAME, "Metaflow pipeline", ha="left", va="center", fontsize=7.5, fontweight="bold", bbox=cut)


def draw() -> Figure:
    """Return the pipeline: its steps in one frame, left to right, joined by arrows, the GPU's two in one box."""
    fig = style.figure(H)
    fig.set_layout_engine("none")  # one axes spans the figure, placed by hand
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    draw_frame(ax)
    found = pipeline()
    gap = (W - 2 * SIDE - sum(map(span, found))) / (len(found) - 1)
    lefts = list(itertools.accumulate((span(unit) + gap for unit in found[:-1]), initial=SIDE))
    for x, unit in zip(lefts, found, strict=True):
        if isinstance(unit, Machine):
            draw_machine(ax, x, unit)
        else:
            draw_step(ax, x, unit, NAMES, 8)
    for x in lefts[1:]:
        arrow(ax, x - gap / 2)
    return fig


def figures() -> dict[Path, bytes]:
    """Return the figure as PDF bytes, and as SVG bytes for the README, by its path."""
    return {OUT: style.pdf(draw), SVG: style.svg(draw)}


def main() -> None:
    """Write the figure to results/."""
    for path, data in figures().items():
        path.write_bytes(data)
        logger.info("wrote %s", path)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
