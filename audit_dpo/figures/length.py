"""Draw how length shapes Selective DPO's ranking and whether it explains the gain: results/figure_length.pdf."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pydantic import JsonValue

import audit_dpo.config
import audit_dpo.log
from audit_dpo.analysis import comparison
from audit_dpo.figures import style
from audit_dpo.length import hardness

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_length.pdf"
MAIN_ORDER = "Qwen2.5-7B"  # Selective DPO's released ranking, from its Qwen2.5-7B reference models: the study's one
CONTROLS = {"len50_dpo": "Len-50 DPO", "easylen50_dpo": "Easy-Len-50 DPO"}  # each set against Selective DPO
JUDGES = {"gpt-4o": True, "deepseek-v3.1": False}  # filled marker for GPT-4o, hollow for DeepSeek V3.1


def curve(lengths: dict[str, JsonValue], order: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    """Return an order's 5% hardness bins' centres and one length statistic per bin, in thousand characters."""
    bins = lengths["uf_model_hardness"][order]["by_hardness"]
    return np.array([b["pct_lo"] + 2.5 for b in bins]), np.array([b[key] / 1000 for b in bins])


def draw_ranking(ax: Axes, lengths: dict[str, JsonValue]) -> None:
    """Draw the median pair length per hardness bin under Selective DPO's ranking, its middle half, and the cut."""
    x, median = curve(lengths, MAIN_ORDER, "median_total")
    low, high = (curve(lengths, MAIN_ORDER, key)[1] for key in ("q25_total", "q75_total"))
    ax.fill_between(x, low, high, color=style.INK, alpha=0.08, linewidth=0)
    ax.plot(x, median, color=style.INK, linewidth=1.8)
    ax.axvline(50, color=style.MUTED, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1.5)
    for x0, text, side in ((48, "kept", "right"), (52, "dropped", "left")):
        ax.text(x0, 0.97, text, transform=ax.get_xaxis_transform(), ha=side, va="top", color=style.MUTED, fontsize=6.5)
    handles = [
        Line2D([], [], color=style.INK, linewidth=1.8, label="median"),
        Patch(color=style.INK, alpha=0.08, linewidth=0, label="middle half of pairs"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.88), fontsize=6.5, handlelength=1.6)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, None)
    ax.set_xlabel("Hardness percentile, Selective DPO’s ranking")
    ax.set_ylabel("Both answers' length (thousand characters)")
    ax.set_title("(a) Length shapes the ranking", loc="left", fontweight="bold")


def draw_gain(ax: Axes, differences: pd.DataFrame) -> None:
    """Draw each control's LC win rate minus Selective DPO's with its 95% interval, per model size and judge."""
    rows = differences.set_index(["model", "arm", "judge"])
    ticks, labels, y = [], [], 0.0
    for model in style.MODELS:
        if model not in rows.index.get_level_values("model"):
            continue
        for arm, name in CONTROLS.items():
            for j, (judge, filled) in enumerate(JUDGES.items()):
                row = rows.loc[(model, arm, judge)]
                color = style.COLORS[arm]
                yj = y - 0.28 * j
                ax.plot([row.ci95_low, row.ci95_high], [yj, yj], color=color, linewidth=1.5, solid_capstyle="butt")
                face = color if filled else "white"
                ax.plot(
                    row.difference,
                    yj,
                    "o",
                    color=color,
                    markerfacecolor=face,
                    markersize=5,
                    markeredgewidth=1,
                    zorder=3,
                )
            ticks.append(y - 0.14)
            labels.append(f"{name}, {style.MODELS[model][0].removeprefix('Qwen3-')}")
            y -= 1
        y -= 0.4
    ax.plot([0, 0], [y + 0.6, 0.45], color=style.MUTED, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1.5)
    ax.text(0, 0.55, "Selective DPO", ha="center", va="bottom", fontsize=6.5, color=style.MUTED)  # over the line's end
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y + 0.6, 0.85)
    ax.set_xlabel("LC win rate gap to Selective DPO (points)")
    ax.set_title("(b) Length does not explain the gain", loc="left", fontweight="bold")
    handles = [
        Line2D([], [], marker="o", linestyle="", color=style.INK, markersize=4.5, label="GPT-4o"),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=style.INK,
            markerfacecolor="white",
            markersize=4.5,
            label="DeepSeek V3.1",
        ),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=6.5, handletextpad=0.1)


def draw(lengths: dict[str, JsonValue], differences: pd.DataFrame) -> Figure:
    """Return the two panels side by side."""
    fig = style.figure(2.2)
    left, right = fig.subplots(1, 2, width_ratios=[0.92, 1.08])
    draw_ranking(left, lengths)
    draw_gain(right, differences)
    right.tick_params(axis="y", length=0, labelsize=7)
    right.spines["left"].set_visible(False)
    for ax in (left, right):
        ax.grid(axis="x" if ax is right else "y")
    return fig


def figures() -> dict[Path, bytes]:
    """Return the figure as PDF bytes by its path, drawn from the length and comparison results."""
    lengths = json.loads(hardness.OUT.read_text(encoding="utf-8"))
    table = pd.read_csv(comparison.OUT)
    differences = table[(table.statistic == "ae_lc_win_rate") & table.arm.isin(CONTROLS)]
    differences = differences[differences.baseline == "selective_dpo"]
    return {OUT: style.pdf(lambda: draw(lengths, differences))}


def main() -> None:
    """Write the figure to results/."""
    for path, data in figures().items():
        path.write_bytes(data)
        logger.info("wrote %s", path)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
