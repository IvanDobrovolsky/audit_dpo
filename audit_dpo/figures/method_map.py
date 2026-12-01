"""Draw the method map, each method's LC win rate against its mean reply length: results/figure_method_map.pdf."""

import logging

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import audit_dpo.config
import audit_dpo.log
from audit_dpo.eval import score
from audit_dpo.figures import style

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "figure_method_map.pdf"
MAIN, SECOND = "gpt-4o", "deepseek-v3.1"  # GPT-4o gives the main numbers: filled points, the arrows' ends
LENGTH, SCORE = "ae_reply_tokens_mean", "ae_lc_win_rate"


def draw_model(ax: Axes, runs: pd.DataFrame, model: str) -> None:
    """Draw one model's methods: both judges' points joined, arrows from Full DPO, and SFT's score as a dashed line."""
    runs = runs.set_index(["arm", "judge"])
    full, sft = runs.loc[("full_dpo", MAIN)], runs.loc[("sft", MAIN)]
    ax.axhline(sft[SCORE], color=style.MUTED, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.text(
        0.01,
        sft[SCORE] + 0.3,
        f"SFT: {sft[SCORE]:.1f}% at {sft[LENGTH]:.0f} tokens",
        color=style.MUTED,
        fontsize=7,
        transform=ax.get_yaxis_transform(),
    )
    for method in audit_dpo.config.METHODS:
        main, second, color = runs.loc[(method, MAIN)], runs.loc[(method, SECOND)], style.COLORS[method]
        ax.plot([main[LENGTH]] * 2, [second[SCORE], main[SCORE]], color=color, linewidth=0.8, alpha=0.6)
        ax.plot(main[LENGTH], second[SCORE], "o", mfc="white", mec=color, mew=1.1, ms=5)
        ax.plot(main[LENGTH], main[SCORE], "o", color=color, mec="white", mew=0.8, ms=7, zorder=4)
        if method != "full_dpo":
            arrow = {
                "arrowstyle": "-|>",
                "color": color,
                "linewidth": 1,
                "shrinkA": 5,
                "shrinkB": 5,
                "mutation_scale": 7,
            }
            ax.annotate("", (main[LENGTH], main[SCORE]), (full[LENGTH], full[SCORE]), arrowprops=arrow)
    trained = runs.drop(index="sft", level="arm")
    pad = 0.12 * (trained[LENGTH].max() - trained[LENGTH].min())
    ax.set_xlim(trained[LENGTH].min() - pad, trained[LENGTH].max() + pad)
    ax.set_ylim(0, 1.1 * runs[SCORE].max())
    ax.grid()
    ax.set_title(style.MODELS[model][0], loc="left")


def draw(results: pd.DataFrame) -> Figure:
    """Return one panel per trained model size in the results, and the methods' and judges' key at the right."""
    models = [model for model in style.MODELS if model in set(results.model)]
    fig = style.figure(2.5)
    axes = fig.subplots(1, len(models), squeeze=False)[0]
    for ax, model in zip(axes, models, strict=True):
        draw_model(ax, results[results.model == model], model)
        ax.set_xlabel("Mean reply length on AlpacaEval 2 (tokens)")
    axes[0].set_ylabel("AlpacaEval 2 LC win rate (%)")
    point = {"marker": "o", "linestyle": "", "mec": "white", "ms": 6}
    handles = [Line2D([], [], color=style.COLORS[m], label=style.LABELS[m], **point) for m in audit_dpo.config.METHODS]
    handles += [
        Line2D([], [], color=style.INK, label=f"judged by {style.JUDGES[MAIN]}", **point),
        Line2D([], [], marker="o", linestyle="", mfc="white", mec=style.INK, ms=5, label=f"by {style.JUDGES[SECOND]}"),
    ]
    fig.legend(handles=handles, loc="outside right center", handletextpad=0.1)
    return fig


def figure() -> bytes:
    """Return the figure as PDF bytes, drawn from the benchmark results."""
    results = pd.read_csv(score.OUT)
    return style.pdf(lambda: draw(results))


def main() -> None:
    """Write the figure to results/."""
    OUT.write_bytes(figure())
    logger.info("wrote %s", OUT)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
