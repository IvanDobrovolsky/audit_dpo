"""Draw the length signature, the H50 pairs by their answers' lengths and class: results/figure_length_signature.pdf."""

import logging

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import audit_dpo.config
import audit_dpo.log
from audit_dpo.figures import style

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_length_signature.pdf"
LIMIT = 15_000  # characters, the axes' end
CLASSES = {  # drawn bottom to top: colour, opacity, marker area, legend label
    "Contested": ("#C8C8C8", 0.5, 1.2, "Contested: the rest"),
    "Confirmed": (style.CONFIRMED, 0.35, 1.4, "Confirmed: all three judges back it"),
    "Reversed": (style.REVERSED, 0.55, 1.6, "Reversed: all three judges against"),
}


def shown(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return the H50 pairs with a class and two non-empty answers, the ones a log-log plot can place."""
    return pairs[(pairs.slice == audit_dpo.config.H50) & (pairs.cls != "Missing") & (pairs.lc > 0) & (pairs.lr > 0)]


def log_axis(ax: Axes) -> None:
    """Label both axes as powers of ten, with minor ticks at 2 to 9 times each, over 10 to 15,000 characters."""
    major = np.arange(1, 5)
    minor = np.log10([m * 10.0**k for k in range(1, 5) for m in range(2, 10) if m * 10**k <= LIMIT])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(major, [f"$10^{k}$" for k in major])
        axis.set_ticks(minor, minor=True)


def draw(pairs: pd.DataFrame) -> Figure:
    """Return every shown pair placed by its UF-chosen and UF-rejected lengths, coloured by class, Reversed on top."""
    fig = style.figure(2.9, 3.2)
    ax = fig.subplots()
    for name, (color, alpha, size, _) in CLASSES.items():
        group = pairs[pairs.cls == name]
        # Log lengths rounded here, not on a log axis: numpy's log10 differs in its last bits between systems, which
        # moved points in the rasterised layer and so changed the PDF's bytes on Linux.
        x, y = (np.round(np.log10(group[column].to_numpy(float)), 6) for column in ("lc", "lr"))
        ax.scatter(x, y, s=size, c=color, alpha=alpha, linewidths=0, rasterized=True)
    end = np.log10(LIMIT)
    ax.plot([0.5, end + 0.5], [0.5, end + 0.5], color=style.INK, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.set_xlim(1, end)
    ax.set_ylim(1, end)
    ax.set_aspect("equal")
    log_axis(ax)
    ax.text(1.15, 3.95, "rejected answer longer", va="top", style="italic", color=style.MUTED)
    ax.text(4.08, 1.15, "chosen answer longer", ha="right", style="italic", color=style.MUTED)
    ax.set_xlabel("UF-chosen answer (characters)")
    ax.set_ylabel("UF-rejected answer (characters)")
    handles = [Line2D([], [], marker="o", ls="", color=c, ms=4, label=k) for c, _, _, k in CLASSES.values()][::-1]
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1, 0.09),
        handletextpad=0.1,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
        borderpad=0.4,
    )
    return fig


def figure() -> bytes:
    """Return the figure as PDF bytes, drawn from the pinned per-pair panel table."""
    pairs = pd.read_parquet(audit_dpo.config.INPUTS["panel_pairs"].path)
    return style.pdf(lambda: draw(shown(pairs)))


def main() -> None:
    """Write the figure to results/."""
    OUT.write_bytes(figure())
    logger.info("wrote %s", OUT)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
