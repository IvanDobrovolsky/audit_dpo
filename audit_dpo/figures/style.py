"""The figures' shared style: a Times-like font, quiet axes, colours, byte-stable PDFs and the keys' order."""

import io
from collections.abc import Callable, Iterable, Mapping

import matplotlib
from matplotlib.figure import Figure

import audit_dpo.eval.config

WIDTH = 5.5  # inches, the NeurIPS text width, so a figure prints at its own size
INK, MUTED, RULE = "#222222", "#8C8C8C", "#E6E6E6"  # text and axes, secondary marks, grid and shading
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


def pdf(draw: Callable[[], Figure]) -> bytes:
    """Return the figure draw builds, in the shared style, as PDF bytes with no creation date, so they never change."""
    with matplotlib.rc_context(STYLE):
        buffer = io.BytesIO()
        draw().savefig(buffer, format="pdf", metadata={"CreationDate": None})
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
