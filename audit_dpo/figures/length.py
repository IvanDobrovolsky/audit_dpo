"""Draw length along Selective DPO's ranking and the length controls against it: results/figure_length.pdf."""

import itertools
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
import audit_dpo.eval.config
import audit_dpo.log
from audit_dpo.analysis import comparison
from audit_dpo.figures import eval_table, style
from audit_dpo.length import difficulty

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_length.pdf"
MAIN_ORDER = "Qwen2.5-7B"  # Selective DPO's released ranking, from its Qwen2.5-7B reference models: the study's one
QUESTION = "Q3"  # the length controls, each against Selective DPO (audit_dpo.analysis.config.COMPARISONS)
JUDGE_STEP = 0.28  # rows between one comparison's judges


def curve(lengths: dict[str, JsonValue], order: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    """Return an order's 5% difficulty bins' centres and one length statistic per bin, in thousand characters."""
    bins = lengths["uf_model_difficulty"][order]["by_difficulty"]
    return np.array([b["pct_lo"] + 2.5 for b in bins]), np.array([b[key] / 1000 for b in bins])


def draw_ranking(ax: Axes, lengths: dict[str, JsonValue]) -> None:
    """Draw the median pair length per difficulty bin under Selective DPO's ranking, its middle half, and the cut."""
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
    ax.set_xlabel("Difficulty percentile, Selective DPO’s ranking")
    ax.set_ylabel("Both answers’ length\n(thousand characters)")  # one line runs off the page
    ax.set_title("(a) Length shapes the ranking", loc="left", fontweight="bold")


def draw_difference(ax: Axes, row: pd.Series, y: float, color: str, judge: str) -> None:
    """Draw one difference on its 95% interval, the main judge's point filled and every other judge's hollow."""
    face = color if judge == audit_dpo.eval.config.MAIN_JUDGE else "white"
    ax.plot([row.ci95_low, row.ci95_high], [y, y], color=color, linewidth=1.5, solid_capstyle="butt")
    ax.plot(row.difference, y, "o", color=color, markerfacecolor=face, markersize=5, markeredgewidth=1, zorder=3)


def mark_pending(ax: Axes, y: float, judge: str) -> None:
    """Write, in place of a judge's point, that it has not judged this size yet."""
    name = audit_dpo.eval.config.JUDGE_NAMES[judge][1]
    ax.text(
        0.02,
        y,
        f"{name}: not judged yet",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        color=style.MUTED,
        fontsize=6,
    )


def draw_gain(ax: Axes, differences: pd.DataFrame) -> None:
    """Draw each control's LC win rate minus its baseline's with its 95% interval, per model size and judge."""
    rows = differences.set_index(["model", "arm", "judge"])
    (baseline,) = differences.baseline.unique()  # one baseline, drawn as the zero line
    judges = style.ordered(differences.judge, audit_dpo.eval.config.JUDGE_NAMES)
    models = style.ordered(differences.model, audit_dpo.config.MODEL_NAMES)
    arms = style.ordered(differences.arm, audit_dpo.config.ARM_NAMES)
    begun = set(zip(differences.model, differences.judge, strict=True))  # a size a judge has not judged is marked
    if missing := {key for key in itertools.product(models, arms, judges) if key[::2] in begun} - set(rows.index):
        raise SystemExit(f"length: no {QUESTION} LC difference for {sorted(missing)}, so the figure would leave it out")
    ticks, labels, y = [], [], 0.0
    for model in models:
        for arm in arms:
            for j, judge in enumerate(judges):
                if (model, judge) in begun:
                    draw_difference(ax, rows.loc[(model, arm, judge)], y - JUDGE_STEP * j, style.COLORS[arm], judge)
                else:
                    mark_pending(ax, y - JUDGE_STEP * j, judge)
            ticks.append(y - JUDGE_STEP * (len(judges) - 1) / 2)
            labels.append(f"{audit_dpo.config.ARM_NAMES[arm]}, {audit_dpo.config.MODEL_NAMES[model][1]}")
            y -= 1
        y -= 0.4
    name = audit_dpo.config.ARM_NAMES[baseline]
    ax.plot([0, 0], [y + 0.6, 0.45], color=style.MUTED, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1.5)
    ax.text(0, 0.55, name, ha="center", va="bottom", fontsize=6.5, color=style.MUTED)  # over the line's end
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y + 0.6, 0.85)
    ax.set_xlabel(f"LC win rate minus {name}’s (95% CI)")
    ax.set_title("(b) The length controls", loc="left", fontweight="bold")
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=style.INK,
            markerfacecolor=style.INK if judge == audit_dpo.eval.config.MAIN_JUDGE else "white",
            markersize=4.5,
            label=audit_dpo.eval.config.JUDGE_NAMES[judge][0],
        )
        for judge in judges
    ]
    # below the panels: inside, it covers some judge's interval
    ax.figure.legend(handles=handles, loc="outside lower right", ncol=len(handles), fontsize=6.5, handletextpad=0.1)


def draw(lengths: dict[str, JsonValue], differences: pd.DataFrame) -> Figure:
    """Return the two panels side by side."""
    fig = style.figure(2.2)
    left, right = fig.subplots(1, 2, width_ratios=[0.86, 1.14])  # so (b)'s x label stays on the page
    draw_ranking(left, lengths)
    draw_gain(right, differences)
    right.tick_params(axis="y", length=0, labelsize=7)
    right.spines["left"].set_visible(False)
    for ax in (left, right):
        ax.grid(axis="x" if ax is right else "y")
    return fig


def read() -> tuple[dict[str, JsonValue], pd.DataFrame]:
    """Return the length results and the length controls' LC differences the figure draws."""
    lengths = json.loads(difficulty.OUT.read_text(encoding="utf-8"))
    table = pd.read_csv(comparison.OUT)
    differences = eval_table.judged(table[(table.question == QUESTION) & (table.statistic == "ae_lc_win_rate")])
    return lengths, eval_table.one_seed(differences)


def figures() -> dict[Path, bytes]:
    """Return the figure as PDF bytes by its path, drawn from the length and comparison results."""
    return {OUT: style.pdf(lambda: draw(*read()))}


def main() -> None:
    """Write the figure to results/."""
    for path, data in figures().items():
        path.write_bytes(data)
        logger.info("wrote %s", path)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
