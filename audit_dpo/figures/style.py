"""The figures' shared style: a Times-like font, quiet axes, colours, diagram boxes, byte-stable files, the keys' order."""

import io
from collections.abc import Callable, Iterable, Mapping

import matplotlib
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import audit_dpo.eval.config

WIDTH = 5.5  # inches, the NeurIPS text width, so a figure prints at its own size
INK, MUTED, RULE = "#222222", "#8C8C8C", "#E6E6E6"  # text and axes, secondary marks, grid and shading
EDGE = "#BDBDBD"  # the outlines of the diagrams' boxes
STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],  # Times-like, as the NeurIPS body text, and shipped with matplotlib
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.axisbelow": True,
    "grid.color": RULE,
    "grid.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.4,
    "lines.solid_capstyle": "round",
    "legend.frameon": False,
    "legend.handlelength": 1.4,
    "pdf.fonttype": 42,  # TrueType: conference checks reject Type 3 fonts
    "svg.fonttype": "path",  # the README's SVG draws its text as shapes, so every browser shows this font
    "svg.hashsalt": "audit_dpo",  # fixed element ids, so the SVG never changes
}
# Okabe and Ito's colour-blind-safe palette; Audit DPO, the method under study, has the strongest colour.
COLORS = {
    "sft": "#B3B3B3",
    "full_dpo": "#4D4D4D",
    "selective_dpo": "#0072B2",
    "audit_dpo": "#D55E00",
    "rand50_dpo": "#CC79A7",
    "len50_dpo": "#E69F00",
    "easylen50_dpo": "#009E73",
    "confirmed_dpo": "#56B4E9",
    "confirmedflipped_dpo": "#000000",
}
REVERSED, CONTESTED, CONFIRMED = "#D55E00", "#D9D9D9", "#0072B2"  # the panel's verdict classes
MODEL_COLORS = {"qwen3-0.6b": REVERSED, "qwen3-1.7b": CONFIRMED, "qwen3-8b": "#009E73"}
POST_HOC = "†"  # after the name of a method added after the first results (audit_dpo.config.ADDED_BACK)


def figure(height: float, width: float = WIDTH) -> Figure:
    """Return an empty figure, the text width wide unless set, laid out so its labels and legends stay inside it."""
    return Figure(figsize=(width, height), layout="constrained")


def tint(color: str, amount: float) -> tuple[float, ...]:
    """Return a colour mixed with white, amount being the colour's share."""
    return tuple(amount * c + 1 - amount for c in to_rgb(color))


def box(ax: Axes, x: float, y: float, w: float, h: float, **props: str | float | tuple) -> None:
    """Draw a diagram's rounded box with its lower left corner at x, y."""
    props = {"facecolor": "white", "edgecolor": EDGE, "linewidth": 0.6} | props
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.035", **props))


def arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], **props: str | float | tuple) -> None:
    """Draw a diagram's thin arrow from start to end."""
    props = {"arrowstyle": "-|>", "mutation_scale": 6, "linewidth": 0.6, "color": INK} | props
    ax.add_patch(FancyArrowPatch(start, end, shrinkA=0, shrinkB=0, **props))


def pdf(draw: Callable[[], Figure]) -> bytes:
    """Return the figure draw builds, in the shared style, as PDF bytes with no creation date, so they never change."""
    return _saved(draw, "pdf", {"CreationDate": None})


def svg(draw: Callable[[], Figure]) -> bytes:
    """Return the figure draw builds, in the shared style, as SVG bytes with no date, so they never change."""
    return _saved(draw, "svg", {"Date": None})


def _saved(draw: Callable[[], Figure], kind: str, metadata: dict[str, None]) -> bytes:
    """Return the figure draw builds, in the shared style, as a file of the kind given, with the metadata given."""
    with matplotlib.rc_context(STYLE):
        buffer = io.BytesIO()
        draw().savefig(buffer, format=kind, metadata=metadata)
    return buffer.getvalue()


def ordered(column: Iterable[str], names: Mapping[str, str | tuple[str, ...]]) -> list[str]:
    """Return a column's keys in config order, the main judge first; stop on a key with no name or a shared name."""
    keys = set(column)
    if unnamed := keys - set(names):
        raise SystemExit(f"no display name for {sorted(unnamed)}: add one next to its definition")
    found = sorted((key for key in names if key in keys), key=lambda key: key != audit_dpo.eval.config.MAIN_JUDGE)
    labels = [names[key] if isinstance(names[key], tuple) else (names[key],) for key in found]
    for kind in map(list, zip(*labels, strict=True)):  # each kind of name, such as a legend's and a table header's
        if len(set(kind)) < len(kind):
            raise SystemExit(f"{found} are named {kind}: give each its own name next to its definition")
    return found
