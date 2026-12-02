"""Pure-pandas/numpy per-pair DPO metrics, batch health stats, and log-ratio-by-length summaries (no torch/trl)."""

import math
import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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

MAX_EXP_ARG = 20.0
LN2 = math.log(2.0)


def safe_exp(value: float) -> float:
    """Return exp(value) clamped to [-MAX_EXP_ARG, MAX_EXP_ARG] so perplexity never overflows."""
    return math.exp(max(-MAX_EXP_ARG, min(MAX_EXP_ARG, float(value))))


def _safe_float(value: float) -> float | None:
    """Return a rounded Python float, or None when NaN or infinite."""
    val = float(value)
    return None if not math.isfinite(val) else round(val, 6)


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    """Return rounded Spearman rank correlation, or None when fewer than 2 points or either array is constant."""
    if len(x) < 2 or float(np.ptp(x)) == 0.0 or float(np.ptp(y)) == 0.0:
        return None
    return _safe_float(spearmanr(x, y).statistic)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Return numerically stable logistic sigmoid on a float64 array."""
    clipped = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


# The kl and k3 names, kept as the published logs use them, are built from log pi_theta - log pi_ref on the dataset's
# own answers (k3 of each answer's per-token mean), not KL(policy || reference), which needs samples from the policy.
def _k3_kl(log_ratio_per_tok: np.ndarray) -> np.ndarray:
    """Return exp(-r) + r - 1 (the form of Schulman's k3) of each answer's mean per-token log-ratio r."""
    clipped = np.clip(-log_ratio_per_tok, -MAX_EXP_ARG, MAX_EXP_ARG)
    return np.exp(clipped) + log_ratio_per_tok - 1.0


def pair_dataframe(records: list[dict[str, float | int | str]]) -> pd.DataFrame:
    """Return a normalized per-pair loss table with fixed column order and derived margin."""
    if not records:
        return pd.DataFrame(columns=PAIR_COLUMNS)
    df = pd.DataFrame(records)
    if "margin" not in df.columns:
        df["margin"] = df["chosen_reward"] - df["rejected_reward"]
    return df[PAIR_COLUMNS].copy()


def check_one_row_per_pair(table: pd.DataFrame, prompt_ids: list[str], what: str) -> None:
    """Stop unless table has exactly one row for each prompt_id, so no run is marked done with pairs lost."""
    got, expected = table["prompt_id"].astype(str), {str(pid) for pid in prompt_ids}
    missing, duplicated, extra = len(expected - set(got)), int(got.duplicated().sum()), len(set(got) - expected)
    if missing or duplicated or extra:
        raise SystemExit(
            f"{what}: {len(got)} rows for {len(expected)} pairs ({missing} missing, {duplicated} duplicated, "
            f"{extra} unknown)"
        )


def _extract_arrays(rows: list[dict[str, float | int | str]]) -> dict[str, np.ndarray]:
    """Convert a list of pair-log dicts into float64 arrays for fast batch metric computation."""
    raw = {
        k: np.array([float(r[k]) for r in rows], dtype=np.float64)
        for k in (
            "dpo_loss",
            "margin",
            "policy_chosen_logp",
            "policy_rejected_logp",
            "ref_chosen_logp",
            "ref_rejected_logp",
            "chosen_tokens",
            "rejected_tokens",
        )
    }
    c_tok, r_tok = np.maximum(raw["chosen_tokens"], 1.0), np.maximum(raw["rejected_tokens"], 1.0)
    c_shift = raw["policy_chosen_logp"] - raw["ref_chosen_logp"]
    r_shift = raw["policy_rejected_logp"] - raw["ref_rejected_logp"]
    return {
        "loss": raw["dpo_loss"],
        "margin": raw["margin"],
        "pc": raw["policy_chosen_logp"],
        "pr": raw["policy_rejected_logp"],
        "rc": raw["ref_chosen_logp"],
        "rr": raw["ref_rejected_logp"],
        "c_tok": c_tok,
        "r_tok": r_tok,
        "c_shift": c_shift,
        "r_shift": r_shift,
        "c_per_tok": c_shift / c_tok,
        "r_per_tok": r_shift / r_tok,
    }


def _kl_and_displacement_metrics(a: dict[str, np.ndarray], p: str) -> dict[str, float]:
    """Compute signed, absolute and k3 log-ratio shifts on the batch's answers (kl/*) and displacement rates."""
    c_shift, r_shift = a["c_shift"], a["r_shift"]
    c_pt, r_pt = a["c_per_tok"], a["r_per_tok"]
    return {
        f"{p}kl/chosen_shift": float(c_shift.mean()),
        f"{p}kl/rejected_shift": float(r_shift.mean()),
        f"{p}kl/diff_shift": float((c_shift - r_shift).mean()),
        f"{p}kl/abs_shift": float(0.5 * (np.abs(c_shift) + np.abs(r_shift)).mean()),
        f"{p}kl/chosen_per_tok": float(c_pt.mean()),
        f"{p}kl/rejected_per_tok": float(r_pt.mean()),
        f"{p}kl/abs_per_tok": float(0.5 * (np.abs(c_pt) + np.abs(r_pt)).mean()),
        f"{p}kl/k3_chosen_per_tok": float(_k3_kl(c_pt).mean()),
        f"{p}kl/k3_rejected_per_tok": float(_k3_kl(r_pt).mean()),
        f"{p}displacement/chosen_drop_rate": float((c_shift < 0).mean()),
        f"{p}displacement/rejected_drop_rate": float((r_shift < 0).mean()),
        f"{p}displacement/both_drop_rate": float(((c_shift < 0) & (r_shift < 0)).mean()),
        f"{p}displacement/both_rise_rate": float(((c_shift > 0) & (r_shift > 0)).mean()),
        f"{p}displacement/ideal_update_rate": float(((c_shift > 0) & (r_shift < 0)).mean()),
        f"{p}displacement/severe_chosen_drop_rate": float((c_pt < -0.1).mean()),
    }


def _nll_and_ppl_metrics(a: dict[str, np.ndarray], p: str) -> dict[str, float]:
    """Compute policy/reference token NLLs, perplexities, and policy-to-ref perplexity ratios."""
    c_tok, r_tok = a["c_tok"], a["r_tok"]
    pc_nll, pr_nll = float((-a["pc"] / c_tok).mean()), float((-a["pr"] / r_tok).mean())
    rc_nll, rr_nll = float((-a["rc"] / c_tok).mean()), float((-a["rr"] / r_tok).mean())
    ppl_c = safe_exp(-float(a["pc"].sum()) / float(c_tok.sum()))
    ppl_r = safe_exp(-float(a["pr"].sum()) / float(r_tok.sum()))
    ref_ppl_c = safe_exp(-float(a["rc"].sum()) / float(c_tok.sum()))
    ref_ppl_r = safe_exp(-float(a["rr"].sum()) / float(r_tok.sum()))
    return {
        f"{p}nll/chosen_per_tok": pc_nll,
        f"{p}nll/rejected_per_tok": pr_nll,
        f"{p}nll/ref_chosen_per_tok": rc_nll,
        f"{p}nll/ref_rejected_per_tok": rr_nll,
        f"{p}nll/chosen_delta_per_tok": pc_nll - rc_nll,
        f"{p}nll/rejected_delta_per_tok": pr_nll - rr_nll,
        f"{p}perplexity/chosen": ppl_c,
        f"{p}perplexity/rejected": ppl_r,
        f"{p}perplexity/ref_chosen": ref_ppl_c,
        f"{p}perplexity/ref_rejected": ref_ppl_r,
        f"{p}perplexity/chosen_ratio": ppl_c / max(ref_ppl_c, 1e-12),
        f"{p}perplexity/rejected_ratio": ppl_r / max(ref_ppl_r, 1e-12),
    }


def _reward_loss_length_metrics(a: dict[str, np.ndarray], p: str, beta: float) -> dict[str, float]:
    """Compute margin quantiles, length-normalized rewards, calibration, gradient weights, and lengths."""
    losses, margin = a["loss"], a["margin"]
    c_tok, r_tok = a["c_tok"], a["r_tok"]
    win_prob = _sigmoid(margin)
    grad_w = _sigmoid(-margin)
    return {
        f"{p}rewards/margin_std": float(margin.std()),
        f"{p}rewards/margin_p10": float(np.percentile(margin, 10)),
        f"{p}rewards/margin_p50": float(np.median(margin)),
        f"{p}rewards/margin_p90": float(np.percentile(margin, 90)),
        f"{p}rewards/abs_margin_mean": float(np.abs(margin).mean()),
        f"{p}rewards/margin_per_tok": float((beta * (a["c_per_tok"] - a["r_per_tok"])).mean()),
        f"{p}rewards/length_norm_accuracy": float((a["c_per_tok"] > a["r_per_tok"]).mean()),
        f"{p}rewards/policy_raw_accuracy": float((a["pc"] > a["pr"]).mean()),
        f"{p}rewards/policy_len_norm_raw_accuracy": float(((a["pc"] / c_tok) > (a["pr"] / r_tok)).mean()),
        f"{p}rewards/ref_raw_accuracy": float((a["rc"] > a["rr"]).mean()),
        f"{p}rewards/ref_len_norm_raw_accuracy": float(((a["rc"] / c_tok) > (a["rr"] / r_tok)).mean()),
        f"{p}loss/std": float(losses.std()),
        f"{p}loss/p10": float(np.percentile(losses, 10)),
        f"{p}loss/p50": float(np.median(losses)),
        f"{p}loss/p90": float(np.percentile(losses, 90)),
        f"{p}loss/p95": float(np.percentile(losses, 95)),
        f"{p}loss/max": float(losses.max()),
        f"{p}loss/mean_win_prob": float(win_prob.mean()),
        f"{p}loss/mean_grad_weight": float(grad_w.mean()),
        f"{p}loss/grad_weight_std": float(grad_w.std()),
        f"{p}loss/brier_score": float(((1.0 - win_prob) ** 2).mean()),
        f"{p}loss/disagree_frac": float((margin < 0).mean()),
        f"{p}loss/extreme_loss_frac": float((losses > 1.5).mean()),
        f"{p}length/chosen_tokens": float(c_tok.mean()),
        f"{p}length/rejected_tokens": float(r_tok.mean()),
        f"{p}length/total_tokens": float((c_tok + r_tok).mean()),
        f"{p}length/diff_chosen_minus_rejected": float((c_tok - r_tok).mean()),
        f"{p}length/ratio_chosen_over_rejected": float((c_tok / r_tok).mean()),
        f"{p}length/chosen_longer_frac": float((c_tok > r_tok).mean()),
    }


def extra_batch_metrics(batch_rows: list[dict[str, float | int | str]], prefix: str, beta: float) -> dict[str, float]:
    """Compute per-batch DPO health metrics (log-ratio shifts, perplexity, displacement, rewards, lengths)."""
    if not batch_rows:
        return {}
    arrays = _extract_arrays(batch_rows)
    return {
        **_kl_and_displacement_metrics(arrays, prefix),
        **_nll_and_ppl_metrics(arrays, prefix),
        **_reward_loss_length_metrics(arrays, prefix, beta),
    }


def _enrich_pair_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-pair derived columns (log-ratio shifts, per-token means, their k3, total tokens) for summaries."""
    work = df.copy()
    c_tok = np.maximum(work["chosen_tokens"].to_numpy(dtype=np.float64), 1.0)
    r_tok = np.maximum(work["rejected_tokens"].to_numpy(dtype=np.float64), 1.0)
    c_shift = (work["policy_chosen_logp"] - work["ref_chosen_logp"]).to_numpy(dtype=np.float64)
    r_shift = (work["policy_rejected_logp"] - work["ref_rejected_logp"]).to_numpy(dtype=np.float64)
    c_pt, r_pt = c_shift / c_tok, r_shift / r_tok
    work["c_tok_safe"] = c_tok
    work["r_tok_safe"] = r_tok
    work["total_tokens"] = work["chosen_tokens"] + work["rejected_tokens"]
    work["chosen_log_ratio"] = c_shift
    work["rejected_log_ratio"] = r_shift
    work["abs_log_ratio"] = 0.5 * (np.abs(c_shift) + np.abs(r_shift))
    work["chosen_kl_per_tok"] = c_pt
    work["rejected_kl_per_tok"] = r_pt
    work["k3_chosen_per_tok"] = _k3_kl(c_pt)
    work["k3_rejected_per_tok"] = _k3_kl(r_pt)
    work["len_norm_diff"] = c_pt - r_pt
    return work


def kl_by_length_bins(df: pd.DataFrame, n_bins: int = 10) -> list[dict[str, float | int | None]]:
    """Return log-ratio shifts, accuracy, perplexity, and displacement binned into total completion-token deciles."""
    if df.empty:
        return []
    work = _enrich_pair_frame(df)
    order = work.sort_values(["total_tokens", "prompt_id"]).index
    bins = np.minimum(n_bins * np.arange(len(work)) // max(len(work), 1), n_bins - 1)
    work["length_bin"] = pd.Series(bins, index=order).reindex(work.index)
    rows: list[dict[str, float | int | None]] = []
    for b, g in work.groupby("length_bin", sort=True):
        c_ppl = safe_exp(-float(g["policy_chosen_logp"].sum()) / float(g["c_tok_safe"].sum()))
        r_ppl = safe_exp(-float(g["policy_rejected_logp"].sum()) / float(g["r_tok_safe"].sum()))
        rows.append(
            {
                "bin": int(b) + 1,
                "n": len(g),
                "tokens_min": int(g["total_tokens"].min()),
                "tokens_max": int(g["total_tokens"].max()),
                "mean_dpo_loss": _safe_float(g["dpo_loss"].mean()),
                "reward_accuracy": _safe_float((g["margin"] > 0).mean()),
                "length_norm_accuracy": _safe_float((g["len_norm_diff"] > 0).mean()),
                "mean_margin": _safe_float(g["margin"].mean()),
                "chosen_drop_rate": _safe_float((g["chosen_log_ratio"] < 0).mean()),
                "chosen_perplexity": _safe_float(c_ppl),
                "rejected_perplexity": _safe_float(r_ppl),
                "mean_chosen_log_ratio": _safe_float(g["chosen_log_ratio"].mean()),
                "mean_rejected_log_ratio": _safe_float(g["rejected_log_ratio"].mean()),
                "mean_abs_log_ratio": _safe_float(g["abs_log_ratio"].mean()),
                "mean_chosen_kl_per_tok": _safe_float(g["chosen_kl_per_tok"].mean()),
                "mean_rejected_kl_per_tok": _safe_float(g["rejected_kl_per_tok"].mean()),
                "mean_k3_chosen_per_tok": _safe_float(g["k3_chosen_per_tok"].mean()),
                "mean_k3_rejected_per_tok": _safe_float(g["k3_rejected_per_tok"].mean()),
            }
        )
    return rows


def _verbosity_summary(work: pd.DataFrame) -> dict[str, float | None]:
    """Compute length-stratified win rates and Spearman length-bias correlations on the full val set."""
    c_long = work["chosen_tokens"] > work["rejected_tokens"]
    r_long = work["rejected_tokens"] > work["chosen_tokens"]
    cl_acc = _safe_float((work.loc[c_long, "margin"] > 0).mean()) if c_long.any() else None
    rl_acc = _safe_float((work.loc[r_long, "margin"] > 0).mean()) if r_long.any() else None
    cl_ln = _safe_float((work.loc[c_long, "len_norm_diff"] > 0).mean()) if c_long.any() else None
    rl_ln = _safe_float((work.loc[r_long, "len_norm_diff"] > 0).mean()) if r_long.any() else None
    gap = _safe_float(cl_acc - rl_acc) if cl_acc is not None and rl_acc is not None else None
    ln_gap = _safe_float(cl_ln - rl_ln) if cl_ln is not None and rl_ln is not None else None
    len_diff = (work["chosen_tokens"] - work["rejected_tokens"]).to_numpy(dtype=np.float64)
    tot = work["total_tokens"].to_numpy(dtype=np.float64)
    margin = work["margin"].to_numpy(dtype=np.float64)
    loss = work["dpo_loss"].to_numpy(dtype=np.float64)
    return {
        "chosen_longer_accuracy": cl_acc,
        "rejected_longer_accuracy": rl_acc,
        "verbosity_accuracy_gap": gap,
        "chosen_longer_len_norm_accuracy": cl_ln,
        "rejected_longer_len_norm_accuracy": rl_ln,
        "verbosity_len_norm_gap": ln_gap,
        "spearman_margin_vs_length_diff": _safe_spearman(margin, len_diff),
        "spearman_abs_margin_vs_total_tokens": _safe_spearman(np.abs(margin), tot),
        "spearman_loss_vs_total_tokens": _safe_spearman(loss, tot),
    }


def _corpus_ppl_summary(work: pd.DataFrame) -> dict[str, float | None]:
    """Compute exact token-weighted corpus perplexities and NLL deltas for policy and reference."""
    c_tok, r_tok = work["c_tok_safe"], work["r_tok_safe"]
    c_ppl = safe_exp(-float(work["policy_chosen_logp"].sum()) / float(c_tok.sum()))
    r_ppl = safe_exp(-float(work["policy_rejected_logp"].sum()) / float(r_tok.sum()))
    rc_ppl = safe_exp(-float(work["ref_chosen_logp"].sum()) / float(c_tok.sum()))
    rr_ppl = safe_exp(-float(work["ref_rejected_logp"].sum()) / float(r_tok.sum()))
    c_nll = float((-work["policy_chosen_logp"] / c_tok).mean())
    r_nll = float((-work["policy_rejected_logp"] / r_tok).mean())
    rc_nll = float((-work["ref_chosen_logp"] / c_tok).mean())
    rr_nll = float((-work["ref_rejected_logp"] / r_tok).mean())
    return {
        "chosen_perplexity": _safe_float(c_ppl),
        "rejected_perplexity": _safe_float(r_ppl),
        "ref_chosen_perplexity": _safe_float(rc_ppl),
        "ref_rejected_perplexity": _safe_float(rr_ppl),
        "chosen_perplexity_ratio": _safe_float(c_ppl / max(rc_ppl, 1e-12)),
        "rejected_perplexity_ratio": _safe_float(r_ppl / max(rr_ppl, 1e-12)),
        "chosen_nll_per_tok": _safe_float(c_nll),
        "rejected_nll_per_tok": _safe_float(r_nll),
        "chosen_nll_delta_per_tok": _safe_float(c_nll - rc_nll),
        "rejected_nll_delta_per_tok": _safe_float(r_nll - rr_nll),
    }


def summarize_val_pairs(
    df: pd.DataFrame, curve: list[dict[str, float | int | str]] | None = None, *, beta: float
) -> dict[str, object]:
    """Return val_metrics.json: corpus loss, accuracy, perplexity, displacement, verbosity and log-ratio shifts."""
    if df.empty:
        return {"n_pairs": 0, "eval_curve": curve or [], "kl_by_length": []}
    work = _enrich_pair_frame(df)
    margin = work["margin"].to_numpy(dtype=np.float64)
    loss = work["dpo_loss"].to_numpy(dtype=np.float64)
    win_prob = _sigmoid(margin)
    grad_w = _sigmoid(-margin)
    c_shift, r_shift = work["chosen_log_ratio"], work["rejected_log_ratio"]
    return {
        "n_pairs": len(work),
        "mean_dpo_loss": _safe_float(loss.mean()),
        "median_dpo_loss": _safe_float(np.median(loss)),
        "std_dpo_loss": _safe_float(loss.std()),
        "p90_dpo_loss": _safe_float(np.percentile(loss, 90)),
        "p95_dpo_loss": _safe_float(np.percentile(loss, 95)),
        "max_dpo_loss": _safe_float(loss.max()),
        "mean_win_prob": _safe_float(win_prob.mean()),
        "brier_score": _safe_float(((1.0 - win_prob) ** 2).mean()),
        "mean_grad_weight": _safe_float(grad_w.mean()),
        "extreme_loss_frac": _safe_float((loss > 1.5).mean()),
        "reward_accuracy": _safe_float((margin > 0).mean()),
        "length_norm_accuracy": _safe_float((work["len_norm_diff"] > 0).mean()),
        "policy_raw_accuracy": _safe_float((work["policy_chosen_logp"] > work["policy_rejected_logp"]).mean()),
        "ref_raw_accuracy": _safe_float((work["ref_chosen_logp"] > work["ref_rejected_logp"]).mean()),
        "mean_margin": _safe_float(margin.mean()),
        "median_margin": _safe_float(np.median(margin)),
        "std_margin": _safe_float(margin.std()),
        "mean_abs_margin": _safe_float(np.abs(margin).mean()),
        "mean_margin_per_tok": _safe_float((beta * work["len_norm_diff"]).mean()),
        "mean_chosen_reward": _safe_float(work["chosen_reward"].mean()),
        "mean_rejected_reward": _safe_float(work["rejected_reward"].mean()),
        "mean_chosen_log_ratio": _safe_float(c_shift.mean()),
        "mean_rejected_log_ratio": _safe_float(r_shift.mean()),
        "mean_abs_log_ratio": _safe_float(work["abs_log_ratio"].mean()),
        "mean_chosen_kl_per_tok": _safe_float(work["chosen_kl_per_tok"].mean()),
        "mean_rejected_kl_per_tok": _safe_float(work["rejected_kl_per_tok"].mean()),
        "mean_k3_chosen_per_tok": _safe_float(work["k3_chosen_per_tok"].mean()),
        "mean_k3_rejected_per_tok": _safe_float(work["k3_rejected_per_tok"].mean()),
        "chosen_drop_rate": _safe_float((c_shift < 0).mean()),
        "rejected_drop_rate": _safe_float((r_shift < 0).mean()),
        "both_drop_rate": _safe_float(((c_shift < 0) & (r_shift < 0)).mean()),
        "ideal_update_rate": _safe_float(((c_shift > 0) & (r_shift < 0)).mean()),
        "severe_chosen_drop_rate": _safe_float((work["chosen_kl_per_tok"] < -0.1).mean()),
        "mean_chosen_tokens": _safe_float(work["chosen_tokens"].mean()),
        "mean_rejected_tokens": _safe_float(work["rejected_tokens"].mean()),
        **_corpus_ppl_summary(work),
        **_verbosity_summary(work),
        "eval_curve": curve or [],
        "kl_by_length": kl_by_length_bins(work),
    }


class HealthMetricsTracker:
    """Enrich HF Trainer train/eval log dicts in-place with perplexity, calibration, gaps, throughput, and GPU VRAM."""

    def __init__(
        self,
        *,
        mode: str,
        base_lr: float,
        max_grad_norm: float = 1.0,
        gpu_mem_fn: Callable[[], dict[str, float]] | None = None,
    ) -> None:
        self.mode = mode
        self.base_lr = float(base_lr)
        self.max_grad_norm = float(max_grad_norm) if max_grad_norm and max_grad_norm > 0 else 1.0
        self._gpu_mem_fn = gpu_mem_fn
        self.t0 = time.monotonic()
        self.last_t = self.t0
        self.last_step = 0
        self.last_tokens = 0.0
        self.last_train_loss: float | None = None
        self.last_train_ppl: float | None = None
        self.last_train_acc: float | None = None
        self.last_train_margin: float | None = None

    def _enrich_opt(self, logs: dict[str, float]) -> None:
        """Attach gradient-clip and LR-fraction metrics to a train log."""
        if "grad_norm" in logs and math.isfinite(float(logs["grad_norm"])):
            gn = float(logs["grad_norm"])
            logs["opt/grad_clipped"] = float(gn >= self.max_grad_norm)
            logs["opt/grad_norm_to_clip_ratio"] = gn / self.max_grad_norm
        if "learning_rate" in logs and self.base_lr > 0:
            logs["opt/lr_fraction"] = float(logs["learning_rate"]) / self.base_lr

    def _enrich_perf(self, logs: dict[str, float], step: int, now: float) -> None:
        """Attach step-time and token-throughput metrics to a train log."""
        dt, dsteps = now - self.last_t, step - self.last_step
        if dt > 0 and dsteps > 0:
            logs["perf/step_time_sec"] = dt / dsteps
        if "num_tokens" in logs:
            tok = float(logs["num_tokens"])
            if dt > 0 and tok > self.last_tokens:
                logs["perf/tokens_per_sec"] = (tok - self.last_tokens) / dt
            self.last_tokens = tok
        self.last_t, self.last_step = now, step

    def _enrich_sft_train(self, logs: dict[str, float]) -> None:
        """Add perplexity, bits-per-token, calibration ratio, and token error rate to an SFT train log."""
        loss = float(logs["loss"])
        ppl = safe_exp(loss)
        logs["perplexity"] = ppl
        logs["bits_per_token"] = loss / LN2
        self.last_train_loss, self.last_train_ppl = loss, ppl
        if "entropy" in logs and float(logs["entropy"]) > 1e-8:
            ent = float(logs["entropy"])
            logs["entropy_bits"] = ent / LN2
            logs["nll_over_entropy"] = loss / ent
        if "mean_token_accuracy" in logs:
            acc = float(logs["mean_token_accuracy"])
            logs["token_error_rate"] = 1.0 - acc
            self.last_train_acc = acc

    def _enrich_sft_eval(self, logs: dict[str, float]) -> None:
        """Add eval perplexity, calibration, token error rate, and train-eval generalization gaps."""
        eloss = float(logs["eval_loss"])
        eppl = safe_exp(eloss)
        logs["eval_perplexity"] = eppl
        logs["eval_bits_per_token"] = eloss / LN2
        if "eval_entropy" in logs and float(logs["eval_entropy"]) > 1e-8:
            ent = float(logs["eval_entropy"])
            logs["eval_entropy_bits"] = ent / LN2
            logs["eval_nll_over_entropy"] = eloss / ent
        if "eval_mean_token_accuracy" in logs:
            eacc = float(logs["eval_mean_token_accuracy"])
            logs["eval_token_error_rate"] = 1.0 - eacc
            if self.last_train_acc is not None:
                logs["eval_acc_gap"] = self.last_train_acc - eacc
        if self.last_train_loss is not None:
            logs["eval_loss_minus_train_loss"] = eloss - self.last_train_loss
        if self.last_train_ppl is not None and self.last_train_ppl > 0:
            logs["eval_perplexity_ratio"] = eppl / self.last_train_ppl

    def _enrich_dpo_gaps(self, logs: dict[str, float], *, is_train: bool) -> None:
        """Track train-eval loss, accuracy, and margin generalization gaps for DPO."""
        if is_train:
            self.last_train_loss = float(logs["loss"])
            if "rewards/accuracies" in logs:
                self.last_train_acc = float(logs["rewards/accuracies"])
            if "rewards/margins" in logs:
                self.last_train_margin = float(logs["rewards/margins"])
            return
        if self.last_train_loss is not None:
            logs["eval_loss_minus_train_loss"] = float(logs["eval_loss"]) - self.last_train_loss
        if self.last_train_acc is not None and "eval_rewards/accuracies" in logs:
            logs["eval_acc_gap"] = self.last_train_acc - float(logs["eval_rewards/accuracies"])
        if self.last_train_margin is not None and "eval_rewards/margins" in logs:
            logs["eval_margin_gap"] = self.last_train_margin - float(logs["eval_rewards/margins"])

    def enrich(self, logs: dict[str, float], step: int) -> None:
        """Mutate ``logs`` in-place with health diagnostics before Trainer records history and calls W&B."""
        is_train = "loss" in logs
        is_eval = "eval_loss" in logs
        if not (is_train or is_eval):
            return
        now = time.monotonic()
        logs["perf/elapsed_min"] = round((now - self.t0) / 60.0, 3)
        if self._gpu_mem_fn is not None:
            logs.update(self._gpu_mem_fn())
        if is_train:
            self._enrich_opt(logs)
            self._enrich_perf(logs, step, now)
            if self.mode == "sft":
                self._enrich_sft_train(logs)
            else:
                self._enrich_dpo_gaps(logs, is_train=True)
        elif self.mode == "sft":
            self._enrich_sft_eval(logs)
        else:
            self._enrich_dpo_gaps(logs, is_train=False)
