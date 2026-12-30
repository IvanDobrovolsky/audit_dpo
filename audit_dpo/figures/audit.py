"""Draw the authors' audit: its estimates, and the raters' chance-corrected agreement: results/figure_audit.pdf."""

import json
import logging
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from pydantic import JsonValue

import audit_dpo.config
import audit_dpo.log
import audit_dpo.panel.config
from audit_dpo.figures import style

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_audit.pdf"
H50, E20 = audit_dpo.config.H50, audit_dpo.config.E20
STATISTICS = {  # marker, colour, name; AC1 in colour, as it parts from κ and α where one class dominates
    "fleiss_kappa": ("o", style.INK, "Fleiss κ"),
    "krippendorff_alpha": ("s", style.MUTED, "Krippendorff α"),
    "gwet_ac1": ("D", style.CONFIRMED, "Gwet AC1"),
}
AUDITED = 3  # the first rater sets are on the 100 audited pairs, with intervals; the rest on whole slices
BARS = (0.667, 0.8)  # Krippendorff's bars for tentative conclusions and for relying on the data
Row = tuple[
    float, str, dict[str, float] | None, str
]  # position, label, share with its interval (None: a header), colour


def estimates(audit: dict[str, JsonValue]) -> list[Row]:
    """Return panel (a)'s rows, two headed groups: the flips' precision, and the share of H50 the authors reverse."""
    estimate = audit["estimates"]["all_h50"]

    def share(key: str) -> dict[str, float]:
        """Return an active PPI estimate with its value under p, as the Wilson intervals have it."""
        return {"p": estimate[key]["theta"], "lo": estimate[key]["lo"], "hi": estimate[key]["hi"]}

    return [
        (0, "Precision of the flips", None, style.INK),
        (-1, "Authors agree", audit["precision"]["precision"], style.REVERSED),
        (-2, "Longer answer agrees", audit["precision"]["length_rule_agrees_with_majority"], style.MUTED),
        (-3.3, f"{H50} reversal rate", None, style.INK),
        (-4.3, "Active PPI (l = 1)", share("l_1"), style.REVERSED),
        (-5.3, "PPI++ (l*)", share("l_star"), style.REVERSED),
        (-6.3, "Audit alone (l = 0)", share("l_0"), style.MUTED),
    ]


def rater_sets(reliability: dict[str, JsonValue]) -> dict[str, dict[str, JsonValue]]:
    """Return panel (b)'s rater sets: the audit's three, then the judges on all of H50 and of E20."""
    audit, judges = reliability["audit"]["all"], reliability["judges"]
    n = len(judges[H50]["per_judge"])
    return {
        "Authors": audit["authors"],
        f"Authors + {n} judges": audit["authors_and_judges"],  # a judge counts where its two orders agree
        f"Authors + {n * len(audit_dpo.panel.config.ORDERS)} judge runs": audit["authors_and_judge_runs"],
        f"{n} judges, all {H50}": judges[H50]["three_judges"],
        f"{n} judges, all {E20}": judges[E20]["three_judges"],
    }


def label_rows(ax: Axes, rows: list[Row]) -> None:
    """Label each row on the y axis, a group's header in bold."""
    ax.set_yticks([y for y, _, _, _ in rows], [label for _, label, _, _ in rows])
    for tick, (_, _, value, _) in zip(ax.get_yticklabels(), rows, strict=True):
        tick.set_fontweight("bold" if value is None else "normal")


def draw_estimates(ax: Axes, rows: list[Row]) -> None:
    """Draw each estimate on its 95% interval with its value, and the 50% the flips' precision must clear."""
    for y, _, value, color in rows:
        if value is None:
            continue
        p, lo, hi = (100 * value[k] for k in ("p", "lo", "hi"))
        ax.plot([lo, hi], [y, y], color=color, linewidth=1.8, solid_capstyle="butt")
        ax.plot(p, y, "o", color=color, markersize=5.5, markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        ax.text(hi + 1.5, y, f"{p:.1f}%", va="center", fontsize=7, color=color)
    ax.plot([50, 50], [-2.5, 0.2], color=style.MUTED, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1.5)
    ax.text(50, 0.25, "50%", ha="center", va="bottom", fontsize=6, color=style.MUTED)
    label_rows(ax, rows)
    ax.set_xlim(20, 98)
    ax.set_xticks([20, 40, 60, 80])
    ax.set_ylim(rows[-1][0] - 0.5, 0.7)
    ax.set_xlabel("Share (%), 95% interval")
    ax.set_title("(a) Audit estimates", loc="left", fontweight="bold")


def draw_reliability(ax: Axes, sets: dict[str, dict[str, JsonValue]]) -> None:
    """Draw each rater set's κ, α and AC1, with bootstrap intervals where there are any, and Krippendorff's bars."""
    rows = [-1.4 * i - 0.5 * (i >= AUDITED) for i in range(len(sets))]  # a gap before the whole slices
    for row, values in zip(rows, sets.values(), strict=True):
        for k, (statistic, (marker, shade, _)) in enumerate(STATISTICS.items()):
            y = row + 0.34 - 0.34 * k
            interval = values.get("bootstrap_95", {}).get(statistic)
            if interval:
                ax.plot([interval["lo"], interval["hi"]], [y, y], color=shade, linewidth=1.3, solid_capstyle="butt")
            size = 4 if marker == "D" else 4.5
            point = {"markeredgecolor": "white", "markeredgewidth": 0.6, "zorder": 3}
            ax.plot(values[statistic]["value"], y, marker, color=shade, markersize=size, **point)
    for bar in BARS:
        ax.axvline(bar, color=style.MUTED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1.5)  # above the grid
        ax.text(bar, 0.65, f"{bar:g}", ha="center", va="bottom", fontsize=6, color=style.MUTED)
    gap = (rows[AUDITED - 1] + rows[AUDITED]) / 2
    ax.axhline(gap, color=style.RULE, linewidth=0.8, zorder=0)
    ax.set_yticks(rows, list(sets))
    ax.set_xlim(0, 1)
    ax.set_ylim(rows[-1] - 0.6, 0.65)
    ax.set_xlabel("Agreement (95% interval on the audit)")
    ax.set_title("(b) Reliability", loc="left", fontweight="bold")
    handles = [
        Line2D([], [], marker=marker, linestyle="", color=shade, markersize=4.5, label=name)
        for marker, shade, name in STATISTICS.values()
    ]
    key = {"loc": "upper center", "bbox_to_anchor": (0.5, -0.24), "ncol": 3, "fontsize": 6.5}
    ax.legend(handles=handles, handletextpad=0.1, columnspacing=1.0, **key)


def draw(audit: dict[str, JsonValue], reliability: dict[str, JsonValue]) -> Figure:
    """Return the two panels side by side, each with an x axis only."""
    fig = style.figure(2.3)
    left, right = fig.subplots(1, 2, width_ratios=[1, 1])
    draw_estimates(left, estimates(audit))
    draw_reliability(right, rater_sets(reliability))
    for ax in (left, right):
        ax.tick_params(axis="y", length=0, labelsize=7)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
    return fig


def figures() -> dict[Path, bytes]:
    """Return the figure as PDF bytes by its path, drawn from the panel's results files."""
    results = audit_dpo.config.RESULTS
    audit = json.loads((results / "panel_audit.json").read_text(encoding="utf-8"))
    reliability = json.loads((results / "panel_reliability.json").read_text(encoding="utf-8"))
    return {OUT: style.pdf(lambda: draw(audit, reliability))}


def main() -> None:
    """Write the figure to results/."""
    for path, data in figures().items():
        path.write_bytes(data)
        logger.info("wrote %s", path)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
