"""Generate Figure 1 (Q1: Anatomy of Selective DPO's Dropped Half) in ICML/NeurIPS publication style."""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import audit_dpo.config
import audit_dpo.log

logger = logging.getLogger(__name__)

EXP1_RESULTS = audit_dpo.config.REPO_ROOT / "experiment_01_judge_panel" / "results"
OUT_DIR = audit_dpo.config.REPO_ROOT / "figures" / "out"

# Okabe-Ito colorblind-safe academic palette.
CRIMSON = "#B1040E"
BLUE = "#0072B2"
GREY = "#999999"
ORANGE = "#E69F00"
TEAL = "#009E73"
CHARCOAL = "#2E2D29"


def apply_paper_style() -> None:
    """Configure clean NeurIPS/ICML matplotlib typography and axes styling."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": CHARCOAL,
            "axes.linewidth": 0.8,
            "figure.dpi": 300,
        }
    )


def _plot_panel_a(ax: plt.Axes, summary: dict[str, object]) -> None:
    """Plot Panel (a): H50 (all, non-tie, ties) vs E20 class composition stacked bars."""
    q1 = summary["q1"]["slices"]
    h50, e20 = audit_dpo.config.H50, audit_dpo.config.E20
    rows = [
        ("H50: Ties\n(n=5,051)", q1[h50]["ties"]),
        ("H50: Non-tie\n(n=25,288)", q1[h50]["nontie"]),
        ("H50: All\n(n=30,339)", q1[h50]["all"]),
        ("E20: All\n(n=12,135)", q1[e20]["all"]),
    ]
    y = np.arange(len(rows))
    rev = np.array([r[1]["Reversed"]["p"] * 100 for r in rows])
    con = np.array([r[1]["Contested or Missing"]["p"] * 100 for r in rows])
    cnf = np.array([r[1]["Confirmed"]["p"] * 100 for r in rows])
    ax.barh(y, rev, color=CRIMSON, height=0.58, label="Reversed (6/6)")
    ax.barh(y, con, left=rev, color=ORANGE, alpha=0.82, height=0.58, label="Contested / Missing")
    ax.barh(y, cnf, left=rev + con, color=BLUE, alpha=0.85, height=0.58, label="Confirmed (6/6)")
    for i in range(len(rows)):
        if rev[i] >= 8:
            ax.text(
                rev[i] / 2, y[i], f"{rev[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", size=7.5
            )
        else:
            ax.text(
                rev[i] + 1.2,
                y[i] + 0.34,
                f"{rev[i]:.2f}%",
                ha="left",
                va="bottom",
                color=CRIMSON,
                fontweight="bold",
                size=7,
            )
        ax.text(rev[i] + con[i] / 2, y[i], f"{con[i]:.1f}%", ha="center", va="center", color=CHARCOAL, size=7.5)
        ax.text(rev[i] + con[i] + cnf[i] / 2, y[i], f"{cnf[i]:.1f}%", ha="center", va="center", color="white", size=7.5)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of preference pairs (%)")
    ax.set_title("(a) Panel Verdict Breakdown (H50 vs. E20)")
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=3, frameon=False, handlelength=1.1, columnspacing=0.8
    )


def _plot_panel_b(ax: plt.Axes, audit: dict[str, object]) -> None:
    """Plot Panel (b): Human author audit precision, length-rule baseline, and Active PPI estimates."""
    prec = audit["precision"]["precision"]
    len_f = audit["precision"]["length_rule_agrees_with_majority"]
    len_a = audit["per_part"]["A"]["length_rule_agrees_with_majority"]
    est_all = audit["estimates"]["all_h50"]
    est_nt = audit["estimates"]["nontie_h50"]
    l1_all, l1_nt, l0_all = est_all["l_1"], est_nt["l_1"], est_all["l_0"]
    entries = [
        ("Flip-check precision\n(Part F, n=50)", prec["p"], prec["lo"], prec["hi"], CRIMSON),
        ("Pick-longer baseline\n(Part F, n=50)", len_f["p"], len_f["lo"], len_f["hi"], GREY),
        ("Pick-longer baseline\n(Part A, n=48)", len_a["p"], len_a["lo"], len_a["hi"], GREY),
        ("Active PPI (l=1)\nAll H50 reversal rate", l1_all["theta"], l1_all["lo"], l1_all["hi"], BLUE),
        ("Active PPI (l=1)\nNon-tie H50 rate", l1_nt["theta"], l1_nt["lo"], l1_nt["hi"], TEAL),
        ("Humans only (l=0)\nAll H50 reversal rate", l0_all["theta"], l0_all["lo"], l0_all["hi"], ORANGE),
    ]
    y = np.arange(len(entries))[::-1]
    ax.axvline(50.0, color=CHARCOAL, linestyle="--", linewidth=0.9, alpha=0.7)
    for pos, (_, p, lo, hi, color) in zip(y, entries, strict=True):
        ax.errorbar(
            p * 100,
            pos,
            xerr=[[(p - lo) * 100], [(hi - p) * 100]],
            fmt="o",
            color=color,
            capsize=3,
            markersize=5.5,
            linewidth=1.5,
        )
        ax.text(hi * 100 + 1.8, pos, f"{p * 100:.1f}%", va="center", ha="left", size=7.5, color=color, weight="bold")
    ax.set_yticks(y, [e[0] for e in entries])
    ax.set_xlim(15, 98)
    ax.set_xlabel("Share agreeing with reversal / majority (%, 95% CI)")
    ax.set_title("(b) Blinded Author Audit & Active PPI")
    ax.grid(axis="x", linestyle=":", alpha=0.45)


def _plot_panel_c(ax: plt.Axes, reliability: dict[str, object]) -> None:
    """Plot Panel (c): Per-judge order consistency (H50 vs E20) and agreement with human author majority."""
    h50, e20 = audit_dpo.config.H50, audit_dpo.config.E20
    judges = ["claude", "gemini", "llama"]
    labels = ["Claude\nHaiku 5.5", "Gemini 3.1\nFlash-Lite", "Llama 3.3\n70B"]
    x = np.arange(len(judges))
    w = 0.25
    e20_oc = [reliability["judges"][e20]["per_judge"][j]["order_consistency"]["p"] * 100 for j in judges]
    h50_oc = [reliability["judges"][h50]["per_judge"][j]["order_consistency"]["p"] * 100 for j in judges]
    ag = [reliability["majority_vs_judge"][j]["agreement"] for j in judges]
    maj = [a["p"] * 100 for a in ag]
    maj_err = [[(a["p"] - a["lo"]) * 100 for a in ag], [(a["hi"] - a["p"]) * 100 for a in ag]]
    ax.bar(x - w, e20_oc, width=w, color=BLUE, alpha=0.85, label="Order consistency (E20)")
    ax.bar(x, h50_oc, width=w, color=TEAL, alpha=0.85, label="Order consistency (H50)")
    ax.bar(x + w, maj, width=w, yerr=maj_err, capsize=2.5, color=CRIMSON, alpha=0.85, label="Agrees w/ human majority")
    for i in range(len(judges)):
        ax.text(x[i] - w, e20_oc[i] + 1.2, f"{e20_oc[i]:.0f}", ha="center", va="bottom", fontsize=7)
        ax.text(x[i], h50_oc[i] + 1.2, f"{h50_oc[i]:.0f}", ha="center", va="bottom", fontsize=7)
        ax.text(x[i] + w, maj[i] + maj_err[1][i] + 1.2, f"{maj[i]:.0f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, labels)
    ax.set_ylim(50, 105)
    ax.set_ylabel("Agreement / consistency (%)")
    ax.set_title("(c) Judge Reliability & Human Alignment")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=False, handlelength=1.1)


def build_figure1(out_dir: Path = OUT_DIR) -> tuple[Path, Path]:
    """Build and save Figure 1 as 300-DPI PDF and PNG; return (pdf_path, png_path)."""
    apply_paper_style()
    summary = json.loads((EXP1_RESULTS / "summary.json").read_text(encoding="utf-8"))
    audit = json.loads((EXP1_RESULTS / "audit.json").read_text(encoding="utf-8"))
    reliability = json.loads((EXP1_RESULTS / "reliability.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), gridspec_kw={"width_ratios": [1.15, 1.25, 1.0]})
    _plot_panel_a(axes[0], summary)
    _plot_panel_b(axes[1], audit)
    _plot_panel_c(axes[2], reliability)
    fig.tight_layout(w_pad=1.6)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path, png_path = out_dir / "fig1_q1_audit.pdf", out_dir / "fig1_q1_audit.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    logger.info("wrote %s and %s", pdf_path, png_path)
    return pdf_path, png_path


if __name__ == "__main__":
    audit_dpo.log.setup()
    build_figure1()
