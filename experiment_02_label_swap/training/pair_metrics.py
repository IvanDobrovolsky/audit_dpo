"""Pure-pandas per-pair loss aggregation and KL-by-length summaries, testable without torch or trl."""

import math

import numpy as np
import pandas as pd

PAIR_COLUMNS = [
    "prompt_id",
    "step",
    "dpo_loss",
    "policy_chosen_logp",
    "policy_rejected_logp",
    "ref_chosen_logp",
    "ref_rejected_logp",
    "chosen_reward",
    "rejected_reward",
    "margin",
    "chosen_tokens",
    "rejected_tokens",
]


def pair_dataframe(records: list[dict[str, float | int | str]]) -> pd.DataFrame:
    """Return a normalized per-pair loss table with fixed column order and derived margin."""
    if not records:
        return pd.DataFrame(columns=PAIR_COLUMNS)
    df = pd.DataFrame(records)
    if "margin" not in df.columns:
        df["margin"] = df["chosen_reward"] - df["rejected_reward"]
    return df[PAIR_COLUMNS].copy()


def _safe_float(value: float) -> float | None:
    """Return a rounded Python float, or None when NaN or infinite."""
    val = float(value)
    return None if not math.isfinite(val) else round(val, 6)


def kl_by_length_bins(df: pd.DataFrame, n_bins: int = 10) -> list[dict[str, float | int | None]]:
    """Return policy-minus-reference log-prob shifts binned by total completion tokens."""
    if df.empty:
        return []
    work = df.copy()
    work["total_tokens"] = work["chosen_tokens"] + work["rejected_tokens"]
    work["chosen_log_ratio"] = work["policy_chosen_logp"] - work["ref_chosen_logp"]
    work["rejected_log_ratio"] = work["policy_rejected_logp"] - work["ref_rejected_logp"]
    work["abs_log_ratio"] = 0.5 * (work["chosen_log_ratio"].abs() + work["rejected_log_ratio"].abs())
    work["chosen_kl_per_tok"] = work["chosen_log_ratio"] / np.maximum(work["chosen_tokens"], 1)
    work["rejected_kl_per_tok"] = work["rejected_log_ratio"] / np.maximum(work["rejected_tokens"], 1)
    order = work.sort_values(["total_tokens", "prompt_id"]).index
    bins = np.minimum(n_bins * np.arange(len(work)) // max(len(work), 1), n_bins - 1)
    work["length_bin"] = pd.Series(bins, index=order).reindex(work.index)
    rows: list[dict[str, float | int | None]] = []
    for b, group in work.groupby("length_bin", sort=True):
        rows.append(
            {
                "bin": int(b) + 1,
                "n": len(group),
                "tokens_min": int(group["total_tokens"].min()),
                "tokens_max": int(group["total_tokens"].max()),
                "mean_dpo_loss": _safe_float(group["dpo_loss"].mean()),
                "mean_chosen_log_ratio": _safe_float(group["chosen_log_ratio"].mean()),
                "mean_rejected_log_ratio": _safe_float(group["rejected_log_ratio"].mean()),
                "mean_abs_log_ratio": _safe_float(group["abs_log_ratio"].mean()),
                "mean_chosen_kl_per_tok": _safe_float(group["chosen_kl_per_tok"].mean()),
                "mean_rejected_kl_per_tok": _safe_float(group["rejected_kl_per_tok"].mean()),
            }
        )
    return rows


def summarize_val_pairs(df: pd.DataFrame, curve: list[dict[str, float | int | str]] | None = None) -> dict[str, object]:
    """Return val_metrics.json payload: overall validation loss, accuracy, margins, KL-by-length, and eval curve."""
    if df.empty:
        return {"n_pairs": 0, "eval_curve": curve or [], "kl_by_length": []}
    chosen_shift = df["policy_chosen_logp"] - df["ref_chosen_logp"]
    rejected_shift = df["policy_rejected_logp"] - df["ref_rejected_logp"]
    return {
        "n_pairs": len(df),
        "mean_dpo_loss": _safe_float(df["dpo_loss"].mean()),
        "median_dpo_loss": _safe_float(df["dpo_loss"].median()),
        "reward_accuracy": _safe_float((df["margin"] > 0).mean()),
        "mean_margin": _safe_float(df["margin"].mean()),
        "mean_chosen_reward": _safe_float(df["chosen_reward"].mean()),
        "mean_rejected_reward": _safe_float(df["rejected_reward"].mean()),
        "mean_chosen_log_ratio": _safe_float(chosen_shift.mean()),
        "mean_rejected_log_ratio": _safe_float(rejected_shift.mean()),
        "mean_chosen_tokens": _safe_float(df["chosen_tokens"].mean()),
        "mean_rejected_tokens": _safe_float(df["rejected_tokens"].mean()),
        "eval_curve": curve or [],
        "kl_by_length": kl_by_length_bins(df),
    }
