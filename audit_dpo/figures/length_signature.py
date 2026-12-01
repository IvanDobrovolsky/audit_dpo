"""Draw the length signature, the H50 pairs by their answers' lengths and class: results/figure_length_signature.pdf."""

import logging

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import audit_dpo.config
import audit_dpo.log
from audit_dpo.figures import style

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_length_signature.pdf"
CLASSES = {  # drawn bottom to top: colour, opacity, marker area, legend label
    "Contested": ("#C8C8C8", 0.5, 1.2, "Contested: the rest"),
    "Confirmed": (style.CONFIRMED, 0.35, 1.4, "Confirmed: all three judges back it"),
    "Reversed": (style.REVERSED, 0.55, 1.6, "Reversed: all three judges against"),
}


def shown(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return the H50 pairs with a class and two non-empty answers, the ones a log-log plot can place."""
    return pairs[(pairs.slice == audit_dpo.config.H50) & (pairs.cls != "Missing") & (pairs.lc > 0) & (pairs.lr > 0)]


def draw(pairs: pd.DataFrame) -> Figure:
    """Return every shown pair placed by its UF-chosen and UF-rejected lengths, coloured by class, Reversed on top."""
    fig = style.figure(2.9, 3.2)
    ax = fig.subplots()
    for name, (color, alpha, size, _) in CLASSES.items():
        group = pairs[pairs.cls == name]
        ax.scatter(group.lc, group.lr, s=size, c=color, alpha=alpha, linewidths=0, rasterized=True)
    ax.plot([5, 2e4], [5, 2e4], color=style.INK, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10, 1.5e4)
    ax.set_ylim(10, 1.5e4)
    ax.set_aspect("equal")
    ax.text(14, 9e3, "rejected answer longer", va="top", style="italic", color=style.MUTED)
    ax.text(1.2e4, 14, "chosen answer longer", ha="right", style="italic", color=style.MUTED)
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
