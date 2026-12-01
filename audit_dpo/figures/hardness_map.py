"""Draw the hardness map, the AI judges' verdicts along Selective DPO's order: results/figure_hardness_map.pdf."""

import logging

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

import audit_dpo.config
import audit_dpo.log
from audit_dpo.figures import style, votes

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_hardness_map.pdf"
E20, H50 = audit_dpo.config.E20, audit_dpo.config.H50
SLICES = {E20: f"{E20}, the easiest fifth", H50: f"{H50}, the half Selective DPO drops"}
STACK = list(votes.CLASSES)[::-1]  # bottom to top: Confirmed first, Reversed last


def shares(pairs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return per slice, for each 2% hardness bin, the share of pairs in each class, of the pairs every judge answered."""
    verdicts = votes.judge_verdicts(pairs)
    whole = ~(verdicts == "X").any(axis=1)  # every judge has both orders
    percentile = 100 * (pairs["rank"] + 0.5) / (pairs["rank"].max() + 1)
    bins = np.floor(percentile / 2) * 2
    table = pd.DataFrame({"slice": pairs.slice, "bin": bins, "cls": votes.classes(votes.net(verdicts))})[whole]
    return {
        name: pd.crosstab(part.bin, part.cls, normalize="index").reindex(columns=STACK, fill_value=0)
        for name, part in table.groupby("slice")
    }


def draw_areas(ax: Axes, part: pd.DataFrame) -> None:
    """Stack one slice's class shares as steps over its hardness bins, Confirmed at the bottom."""
    edges = np.append(part.index.to_numpy(), part.index[-1] + 2)
    x = np.repeat(edges, 2)[1:-1]
    bottom = np.zeros(len(x))
    for name in STACK:
        height = np.repeat(100 * part[name].to_numpy(), 2)
        ax.fill_between(x, bottom, bottom + height, color=votes.CLASSES[name][1], linewidth=0)
        bottom += height


def bracket_slices(ax: Axes, by_slice: dict[str, pd.DataFrame]) -> None:
    """Name each judged slice above its span, and the unjudged middle."""
    for name, label in SLICES.items():
        lo, hi = by_slice[name].index.min(), by_slice[name].index.max() + 2
        ax.annotate(
            "",
            (lo + 0.3, 103.5),
            (hi - 0.3, 103.5),
            annotation_clip=False,
            arrowprops={"arrowstyle": "|-|", "linewidth": 0.6, "color": style.INK, "mutation_scale": 2},
        )
        ax.text((lo + hi) / 2, 105.5, label, ha="center", va="bottom", clip_on=False)
    gap = (by_slice[E20].index.max() + 2 + by_slice[H50].index.min()) / 2
    ax.text(gap, 50, "not judged", ha="center", va="center", color=style.MUTED, style="italic")


def draw(by_slice: dict[str, pd.DataFrame]) -> Figure:
    """Return the share of pairs in each class along Selective DPO's hardness order, the classes named at the right."""
    fig = style.figure(2.4)
    ax = fig.subplots()
    for part in by_slice.values():
        draw_areas(ax, part)
    bracket_slices(ax, by_slice)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Hardness percentile under Selective DPO’s order (0 = easiest)")
    ax.set_ylabel("Share of pairs (%)")
    handles = [Patch(color=color, label=name) for name, (_, color, _) in votes.CLASSES.items()]
    fig.legend(
        handles=handles,
        loc="outside right center",
        handlelength=1,
        title="Three AI judges",
        title_fontsize=8,
        alignment="left",
    )
    return fig


def figure() -> bytes:
    """Return the figure as PDF bytes, drawn from the pinned per-pair panel table."""
    pairs = pd.read_parquet(audit_dpo.config.INPUTS["panel_pairs"].path)
    return style.pdf(lambda: draw(shares(pairs)))


def main() -> None:
    """Write the figure to results/."""
    OUT.write_bytes(figure())
    logger.info("wrote %s", OUT)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
