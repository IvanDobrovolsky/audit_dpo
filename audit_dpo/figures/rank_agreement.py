"""Draw our models' difficulty rank against Selective DPO's, bin by bin: results/figure_rank_agreement.pdf."""

import json
import logging
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

import audit_dpo.analysis.config
import audit_dpo.config
import audit_dpo.log
from audit_dpo.analysis import agreement
from audit_dpo.figures import style

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_rank_agreement.pdf"


def draw(bins: pd.DataFrame, rho: dict[str, tuple[float, float]]) -> Figure:
    """Return, per 2% bin of Selective DPO's ranking, the median and middle half of our models' rank of those pairs."""
    fig = style.figure(2.7, 2.9)
    ax = fig.subplots()
    for model in style.ordered(bins.model, audit_dpo.config.MODEL_NAMES):
        part, color = bins[bins.model == model], style.MODEL_COLORS[model]
        x = part.pct_lo + 1  # each bin's centre
        ax.fill_between(x, part.q25, part.q75, color=color, alpha=0.15, linewidth=0)
        name = audit_dpo.config.MODEL_NAMES[model][0]
        label = f"{name}: ρ = {rho[model][0]:.2f}, same H50 {100 * rho[model][1]:.0f}%"
        ax.plot(x, part["median"], color=color, linewidth=1.4, label=label)
    for line in (ax.axvline, ax.axhline):  # the H50 cut on each ranking
        line(50, color=style.MUTED, linewidth=0.5, linestyle=(0, (1, 2)), zorder=0.8)
    ax.plot(
        [0, 100], [0, 100], color=style.MUTED, linewidth=0.8, linestyle=(0, (3, 2)), label="identical ranking (y = x)"
    )
    ax.fill_between([], [], [], color=style.MUTED, alpha=0.25, linewidth=0, label="middle half of the pairs")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_aspect("equal")
    ax.grid()
    ax.set_xlabel("Difficulty percentile, Selective DPO (Qwen2.5-7B)")
    ax.set_ylabel("Difficulty percentile, our model")
    key = ax.legend(loc="upper left", fontsize=6.5, handlelength=1.4, frameon=True, facecolor="white", edgecolor="none")
    key.set_zorder(0.9)  # over the grid and the cuts, under the data
    return fig


def figures() -> dict[Path, bytes]:
    """Return the figure as PDF bytes by its path, from the rank bins and the agreement results."""
    bins = pd.read_csv(agreement.BINS)
    runs = json.loads(agreement.OUT.read_text(encoding="utf-8"))["our_runs"]
    losses, order = audit_dpo.analysis.config.PRIMARY_LOSSES, audit_dpo.analysis.config.PRIMARY_ORDER
    scores = {model: runs[f"{model} {losses}"][order]["vs_learning_order"] for model in set(bins.model)}
    rho = {model: (score["spearman"], score["overlap"]) for model, score in scores.items()}  # overlap: shared H50
    return {OUT: style.pdf(lambda: draw(bins, rho))}


def main() -> None:
    """Write the figure to results/."""
    for path, data in figures().items():
        path.write_bytes(data)
        logger.info("wrote %s", path)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
