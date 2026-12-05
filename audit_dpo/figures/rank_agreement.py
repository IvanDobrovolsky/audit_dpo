"""Draw our models' difficulty rank against Selective DPO's, pair by pair: results/figure_rank_agreement.pdf."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

import audit_dpo.config
import audit_dpo.log
import audit_dpo.train.config
from audit_dpo.analysis import agreement
from audit_dpo.figures import style

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_rank_agreement.pdf"
COLORS = {"qwen3-0.6b": style.REVERSED, "qwen3-1.7b": style.CONFIRMED}
BIN = 2  # percentiles per bin of Selective DPO's ranking


def ranks(folder: Path) -> pd.DataFrame:
    """Return each pair's difficulty percentile under Selective DPO's ranking and under each of our models' held-out loss."""
    table = pd.read_csv(audit_dpo.config.INPUTS["selector"].path, usecols=["prompt_id", "learning_order"])
    for model in COLORS:
        path = folder / model / audit_dpo.train.config.PER_PAIR_LOSSES["heldout_2fold"]
        losses = pd.read_parquet(path, columns=["prompt_id", "dpo_loss"]).rename(columns={"dpo_loss": model})
        table = table.merge(losses, on="prompt_id")
    return table.drop(columns="prompt_id").rank(pct=True) * 100  # 0 = easiest, as low loss is easy


def draw(table: pd.DataFrame, rho: dict[str, tuple[float, float]]) -> Figure:
    """Return, per 2% bin of Selective DPO's ranking, the median and middle half of our models' rank of those pairs."""
    fig = style.figure(2.7, 2.9)
    ax = fig.subplots()
    bins = np.floor(table.learning_order.clip(upper=99.999) / BIN) * BIN + BIN / 2
    for model, color in COLORS.items():
        groups = table[model].groupby(bins)
        x = groups.median().index
        ax.fill_between(x, groups.quantile(0.25), groups.quantile(0.75), color=color, alpha=0.15, linewidth=0)
        label = f"{style.MODELS[model][0]}: ρ = {rho[model][0]:.2f}, same H50 {100 * rho[model][1]:.0f}%"
        ax.plot(x, groups.median(), color=color, linewidth=1.4, label=label)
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
    """Return the figure as PDF bytes by its path, from the pinned losses and the agreement results."""
    table = ranks(audit_dpo.config.REVISIONS["eval"].folder)
    runs = json.loads(agreement.OUT.read_text(encoding="utf-8"))["our_runs"]
    scores = {model: runs[f"{model} heldout_2fold"]["qwen-2.5-7b"]["vs_learning_order"] for model in COLORS}
    rho = {model: (score["spearman"], score["overlap"]) for model, score in scores.items()}  # overlap: shared H50
    return {OUT: style.pdf(lambda: draw(table, rho))}


def main() -> None:
    """Write the figure to results/."""
    for path, data in figures().items():
        path.write_bytes(data)
        logger.info("wrote %s", path)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
