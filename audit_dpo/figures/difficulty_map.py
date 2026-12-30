"""Draw the difficulty map, the AI judges' verdicts along Selective DPO's order: results/figure_difficulty_map.pdf."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

import audit_dpo.config
import audit_dpo.log
from audit_dpo.figures import style

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_difficulty_map.pdf"
BINS = audit_dpo.config.RESULTS / "panel_difficulty_bins.csv"  # per slice and 2% bin, the pairs by verdicts against
E20, H50 = audit_dpo.config.E20, audit_dpo.config.H50
SLICES = {E20: f"{E20} – Easiest 20%", H50: f"{H50} – Most difficult 50%"}
# Bottom to top, each class of the pairs every judge answered: how many of its six verdicts go against the UF label,
# its colour, and its verdicts for–against. Its ends are the panel's Confirmed and Reversed.
CLASSES = {
    "Confirmed": ((0,), "#0072B2", "6–0"),
    "Lean confirm": ((1, 2), "#9CC4E2", "5–1, 4–2"),
    "Even": ((3,), "#E6E6E6", "3–3"),
    "Lean reverse": ((4, 5), "#F2B48A", "2–4, 1–5"),
    "Reversed": ((6,), "#D55E00", "0–6"),
}


def shares(bins: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return per slice, for each 2% difficulty bin, the share of pairs in each class, of the pairs every judge answered."""
    counts = pd.DataFrame(
        {name: bins[[f"against_{k}" for k in ks]].sum(axis=1) for name, (ks, _, _) in CLASSES.items()}
    )
    counts.index = pd.MultiIndex.from_frame(bins[["slice", "pct_lo"]])
    by_bin = counts.div(counts.sum(axis=1), axis=0)
    return {name: part.droplevel("slice") for name, part in by_bin.groupby("slice")}


def draw_areas(ax: Axes, part: pd.DataFrame) -> None:
    """Stack one slice's class shares as steps over its difficulty bins, Confirmed at the bottom."""
    edges = np.append(part.index.to_numpy(), part.index[-1] + 2)
    x = np.repeat(edges, 2)[1:-1]
    bottom = np.zeros(len(x))
    for name, (_, color, _) in CLASSES.items():
        height = np.repeat(100 * part[name].to_numpy(), 2)
        ax.fill_between(x, bottom, bottom + height, color=color, linewidth=0)
        bottom += height


def bracket_slices(ax: Axes, by_slice: dict[str, pd.DataFrame]) -> None:
    """Name each judged slice above its span, and the unjudged middle."""
    for name, label in SLICES.items():
        lo, hi = by_slice[name].index.min(), by_slice[name].index.max() + 2
        ax.annotate(
            "",
            (lo, 103.5),
            (hi, 103.5),
            annotation_clip=False,
            arrowprops={
                "arrowstyle": "|-|",
                "linewidth": 0.6,
                "color": style.INK,
                "mutation_scale": 2,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        ax.text((lo + hi) / 2, 105.5, label, ha="center", va="bottom", clip_on=False)
    gap = (by_slice[E20].index.max() + 2 + by_slice[H50].index.min()) / 2
    ax.text(gap, 50, "not judged", ha="center", va="center", color=style.MUTED, style="italic")


def draw(by_slice: dict[str, pd.DataFrame]) -> Figure:
    """Return the share of pairs in each class along Selective DPO's difficulty order, the classes named below."""
    fig = style.figure(2.5)
    ax = fig.subplots()
    for part in by_slice.values():
        draw_areas(ax, part)
    bracket_slices(ax, by_slice)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 10, 20, 50, 60, 70, 80, 90, 100])  # ticks where pairs were judged, so 20 and 50 are marked
    ax.set_ylim(0, 100)
    ax.set_xlabel("Difficulty percentile (Selective DPO loss)")
    ax.set_ylabel("Share of pairs (%)")
    handles = [Patch(color=color, label=f"{name} ({split})") for name, (_, color, split) in CLASSES.items()]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=len(handles),
        handlelength=1,
        columnspacing=1.2,
        title="Six verdicts (3 judges × 2 orders), backing–against the UF label",
        title_fontsize=style.STYLE["legend.fontsize"],
    )
    return fig


def figures() -> dict[Path, bytes]:
    """Return the figure as PDF bytes by its path, drawn from the panel's binned verdicts."""
    bins = pd.read_csv(BINS)
    return {OUT: style.pdf(lambda: draw(shares(bins)))}


def main() -> None:
    """Write the figure to results/."""
    for path, data in figures().items():
        path.write_bytes(data)
        logger.info("wrote %s", path)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
