"""Generate Figure 2 (Q3: How Selective DPO Entangles Difficulty with Length) in ICML/NeurIPS style."""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import audit_dpo.config
import audit_dpo.log
from figures.fig1_audit import BLUE, CHARCOAL, CRIMSON, GREY, ORANGE, TEAL, apply_paper_style

logger = logging.getLogger(__name__)

EXP3_RESULTS = audit_dpo.config.REPO_ROOT / "experiment_03_length_vs_hardness" / "results"
OUT_DIR = audit_dpo.config.REPO_ROOT / "figures" / "out"


def _plot_panel_a(ax: plt.Axes, lvh: dict[str, object]) -> None:
    """Plot Panel (a): U-shaped median total response length across 20 hardness bins for all 4 selectors."""
    models = lvh["uf_model_hardness"]
    styles = [
        ("Qwen2.5-7B", CRIMSON, 2.2, "-"),
        ("Gemma", BLUE, 1.4, "--"),
        ("Llama", TEAL, 1.4, "-."),
        ("Mistral", ORANGE, 1.4, ":"),
    ]
    for name, color, lw, ls in styles:
        bins = models[name]["by_hardness"]
        x = np.array([b["pct_lo"] + 2.5 for b in bins])
        med = np.array([b["median_total"] for b in bins]) / 1000.0
        ax.plot(x, med, color=color, linewidth=lw, linestyle=ls, label=name)
        if name == "Qwen2.5-7B":
            q25 = np.array([b["q25_total"] for b in bins]) / 1000.0
            q75 = np.array([b["q75_total"] for b in bins]) / 1000.0
            ax.fill_between(x, q25, q75, color=color, alpha=0.12)
    ax.axvline(50.0, color=CHARCOAL, linestyle="--", linewidth=0.9, alpha=0.8)
    ax.text(51.5, 5.2, "Selective DPO\ndrop cutoff (50%)", fontsize=7.5, color=CHARCOAL, va="top")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Hardness percentile (0 = easiest, 100 = hardest)")
    ax.set_ylabel("Total answer length (×1,000 chars)")
    ax.set_title("(a) U-Shaped Length Curve Across 4 Selectors")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.5)


def _plot_panel_b(ax: plt.Axes, lvh: dict[str, object]) -> None:
    """Plot Panel (b): Difficulty band composition and |z| margin growth across 10 length deciles."""
    qwen = lvh["uf_model_hardness"]["Qwen2.5-7B"]
    decs = qwen["by_length_decile"]
    x = np.array([d["decile"] for d in decs])
    b_e20 = np.array([d["band_E20"] * 100 for d in decs])
    b_20_50 = np.array([d["band_20_50"] * 100 for d in decs])
    b_50_80 = np.array([d["band_50_80"] * 100 for d in decs])
    b_h20 = np.array([d["band_H20"] * 100 for d in decs])
    ax.bar(x, b_e20, color=BLUE, alpha=0.85, label="E20 (easiest 20%)")
    ax.bar(x, b_20_50, bottom=b_e20, color=TEAL, alpha=0.75, label="20–50% (kept)")
    ax.bar(x, b_50_80, bottom=b_e20 + b_20_50, color=ORANGE, alpha=0.75, label="50–80% (dropped)")
    ax.bar(x, b_h20, bottom=b_e20 + b_20_50 + b_50_80, color=CRIMSON, alpha=0.82, label="H20 (hardest 20%)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    abs_z = np.array([d["median_abs_z_rel"] for d in decs])
    ax2.plot(x, abs_z, color=CHARCOAL, marker="o", markersize=3.5, linewidth=1.8, label="Median |z| (rel.)")
    ax2.set_ylabel("Relative median |margin| (|z|)", color=CHARCOAL)
    ax2.set_ylim(0, 2.6)
    ax.set_xticks(x)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Total-length decile (1 = shortest, 10 = longest)")
    ax.set_ylabel("Share in hardness band (%)")
    rho = qwen["spearman_abs_margin_vs_total"]
    ax.set_title(f"(b) Margin Growth (ρ={rho:.2f}) & Band Share")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=False, fontsize=7.2)


def _plot_panel_c(ax: plt.Axes, lvh: dict[str, object]) -> None:
    """Plot Panel (c): Chosen-longer share (chat vs task), task share, and score-tie share by hardness."""
    bins = lvh["uf_model_hardness"]["Qwen2.5-7B"]["by_hardness"]
    x = np.array([b["pct_lo"] + 2.5 for b in bins])
    ax.plot(x, [b["chosen_longer_chat"] * 100 for b in bins], color=BLUE, lw=2.0, label="Chosen longer (Chat)")
    ax.plot(x, [b["chosen_longer_task"] * 100 for b in bins], color=TEAL, lw=1.6, ls="--", label="Chosen longer (Task)")
    ax.plot(x, [b["task_share"] * 100 for b in bins], color=ORANGE, lw=1.6, ls="-.", label="Task prompt share")
    ax.plot(x, [b["tie_share"] * 100 for b in bins], color=CRIMSON, lw=1.8, ls=":", label="GPT-4 score-tie share")
    ax.axvline(50.0, color=CHARCOAL, linestyle="--", linewidth=0.9, alpha=0.8)
    ax.axhline(50.0, color=GREY, linestyle=":", linewidth=0.8, alpha=0.7)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 90)
    ax.set_xlabel("Hardness percentile (Qwen2.5-7B)")
    ax.set_ylabel("Share of pairs (%)")
    ax.set_title("(c) Verbosity Bias, Task Regime & Score Ties")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(frameon=False, loc="upper right", fontsize=7.3)


def _plot_panel_d(ax: plt.Axes, subsets: dict[str, object]) -> None:
    """Plot Panel (d): Controlled training subset distributions across the 10 length deciles."""
    arms = subsets["arms"]
    x = np.arange(1, 11)
    ax.plot(
        x, arms["easy50"]["per_length_group"], color=CRIMSON, lw=2.2, marker="o", ms=4, label="Easy-50 (Selective DPO)"
    )
    ax.plot(
        x,
        arms["len50"]["per_length_group"],
        color=ORANGE,
        lw=1.8,
        ls="--",
        marker="s",
        ms=3.5,
        label="Len-50 (KS=0.006)",
    )
    ax.plot(x, arms["easylen50"]["per_length_group"], color=BLUE, lw=1.8, ls="-.", label="Easy-Len-50 (flat 3,034)")
    ax.plot(x, arms["rand50"]["per_length_group"], color=GREY, lw=1.4, ls=":", label="Rand-50 (random half)")
    ax.set_xticks(x)
    ax.set_ylim(1000, 4200)
    ax.set_xlabel("Total-length decile (1 = shortest, 10 = longest)")
    ax.set_ylabel("Training pairs kept per decile")
    ax.set_title("(d) Length-Controlled Training Subsets")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)


def build_figure2(out_dir: Path = OUT_DIR) -> tuple[Path, Path]:
    """Build and save Figure 2 as 300-DPI PDF and PNG; return (pdf_path, png_path)."""
    apply_paper_style()
    lvh = json.loads((EXP3_RESULTS / "length_vs_hardness.json").read_text(encoding="utf-8"))
    subsets = json.loads((EXP3_RESULTS / "length_subsets.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6))
    _plot_panel_a(axes[0, 0], lvh)
    _plot_panel_b(axes[0, 1], lvh)
    _plot_panel_c(axes[1, 0], lvh)
    _plot_panel_d(axes[1, 1], subsets)
    fig.tight_layout(h_pad=2.4, w_pad=2.2)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path, png_path = out_dir / "fig2_q3_length_hardness.pdf", out_dir / "fig2_q3_length_hardness.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    logger.info("wrote %s and %s", pdf_path, png_path)
    return pdf_path, png_path


if __name__ == "__main__":
    audit_dpo.log.setup()
    build_figure2()
