"""Compare Experiment 2's per-pair Qwen3 DPO losses against Selective DPO's released learning orders."""

import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import JsonValue
from scipy.stats import kendalltau, spearmanr

import audit_dpo.config
import audit_dpo.log
from audit_dpo import ultrafeedback
from experiment_02_label_swap import config

logger = logging.getLogger(__name__)

ORDERINGS = {
    "Qwen2.5-7B": "selector",
    "Gemma": "selector_gemma",
    "Llama": "selector_llama",
    "Mistral": "selector_mistral",
}


def _rounded(x: float, digits: int = 4) -> float | None:
    """Round a float to ``digits`` decimals, mapping NaN/inf to None."""
    return None if not math.isfinite(x) else round(float(x), digits)


def compare_losses(model_losses: pd.DataFrame, reference_table: pd.DataFrame) -> dict[str, JsonValue]:
    """Compare one per-pair loss table against Selective DPO's reference rank, slices and total length."""
    joined = reference_table.merge(
        model_losses[["prompt_id", "dpo_loss", "margin", "chosen_tokens", "rejected_tokens"]],
        on="prompt_id",
        how="inner",
        validate="1:1",
    )
    if joined.empty:
        return {"n_matched": 0}
    loss = joined["dpo_loss"].to_numpy(dtype=np.float64)
    ref_loss = joined["ref_loss"].to_numpy(dtype=np.float64)
    total_chars = (joined["lc"] + joined["lr"]).to_numpy(dtype=np.float64)
    n = len(joined)
    hard_cut = n - n // 2
    model_rank = pd.Series(loss).rank(method="first").to_numpy() - 1
    model_hard = model_rank >= hard_cut
    ref_hard = joined["in_h50"].to_numpy(dtype=bool)
    model_easy20 = model_rank < n // 5
    ref_easy20 = (joined["slice"] == audit_dpo.config.E20).to_numpy()
    margin = joined["margin"].to_numpy(dtype=np.float64)
    return {
        "n_matched": n,
        "mean_dpo_loss": _rounded(float(loss.mean()), 6),
        "median_dpo_loss": _rounded(float(np.median(loss)), 6),
        "spearman_vs_ref_loss": _rounded(spearmanr(loss, ref_loss).statistic),
        "kendall_vs_ref_loss": _rounded(kendalltau(loss, ref_loss).statistic),
        "hard50_overlap": _rounded(float((model_hard & ref_hard).sum() / max(int(ref_hard.sum()), 1))),
        "easy20_overlap": _rounded(float((model_easy20 & ref_easy20).sum() / max(int(ref_easy20.sum()), 1))),
        "spearman_loss_vs_total_chars": _rounded(spearmanr(loss, total_chars).statistic),
        "spearman_abs_margin_vs_total_chars": _rounded(spearmanr(np.abs(margin), total_chars).statistic),
    }


def load_reference() -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Load the ranked UltraFeedback pairs and all four Selective DPO difficulty orderings."""
    pairs = ultrafeedback.load_ranked_pairs()[["prompt_id", "in_h50", "slice", "lc", "lr", "tie"]]
    orders: dict[str, pd.Series] = {}
    for name, pin in ORDERINGS.items():
        df = pd.read_csv(audit_dpo.config.INPUTS[pin].path, usecols=["prompt_id", "learning_order"])
        orders[name] = df.set_index("prompt_id")["learning_order"]
    return pairs, orders


def evaluate_sources(sources: dict[str, Path]) -> dict[str, JsonValue]:
    """Compare each available per-pair loss Parquet file against all four Selective DPO orderings."""
    pairs, orders = load_reference()
    report: dict[str, JsonValue] = {}
    for label, path in sources.items():
        if not path.exists():
            continue
        model_losses = pd.read_parquet(path)
        per_order: dict[str, JsonValue] = {}
        for name, ref_series in orders.items():
            ref = pairs.assign(ref_loss=pairs["prompt_id"].map(ref_series).astype(float))
            per_order[name] = compare_losses(model_losses, ref)
        report[label] = per_order
    return report


def main() -> None:
    """Compute hardness_check.json from pulled Experiment 2 per-pair loss Parquet files."""
    sources = {
        "full_dpo_online": config.RUNS_DIR / "qwen3-0.6b" / "full_dpo" / "seed42" / "pair_losses_train.parquet",
        "two_fold_heldout": (
            config.RUNS_DIR / "qwen3-0.6b" / "hardness_2fold" / "seed42" / "pair_losses_heldout.parquet"
        ),
    }
    report = evaluate_sources(sources)
    if not report:
        sys.exit("hardness: no pair_losses parquet files found under runs/exp2/; rsync GPU outputs back first")
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS / "hardness_check.json"
    out.write_bytes((json.dumps(report, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    logger.info("wrote %s", out.relative_to(audit_dpo.config.REPO_ROOT).as_posix())


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
