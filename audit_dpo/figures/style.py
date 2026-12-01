"""The figures' shared style: the paper's Times-like font, quiet axes, run names and colours, byte-stable PDFs."""

import io
from collections.abc import Callable

import matplotlib
from matplotlib.figure import Figure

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
}
LABELS = {
    "sft": "SFT",
    "full_dpo": "Full DPO",
    "selective_dpo": "Selective DPO",
    "audit_dpo": "Audit DPO",
    "rand50_dpo": "Rand-50 DPO",
    "len50_dpo": "Len-50 DPO",
    "easylen50_dpo": "Easy-Len-50 DPO",
}
JUDGES = {"gpt-4o": "GPT-4o", "deepseek-v3.1": "DeepSeek V3.1"}  # GPT-4o's points are filled, DeepSeek's hollow
MODELS = {"qwen3-0.6b": ("Qwen3-0.6B", "s"), "qwen3-1.7b": ("Qwen3-1.7B", "o")}  # name and marker, small to large
REVERSED, CONTESTED, CONFIRMED = "#D55E00", "#D9D9D9", "#0072B2"  # the panel's verdict classes
BACKING = {"facecolor": "white", "edgecolor": "none", "pad": 0.4}  # behind a value written over a line


def figure(height: float, width: float = WIDTH) -> Figure:
    """Return an empty figure, the text width wide unless set, laid out so its labels and legends stay inside it."""
    return Figure(figsize=(width, height), layout="constrained")


def pdf(draw: Callable[[], Figure]) -> bytes:
    """Return the figure draw builds, in the shared style, as PDF bytes with no creation date, so they never change."""
    with matplotlib.rc_context(STYLE):
        buffer = io.BytesIO()
        draw().savefig(buffer, format="pdf", metadata={"CreationDate": None})
    return buffer.getvalue()
