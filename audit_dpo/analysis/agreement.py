"""Measure how well our per-pair DPO losses agree with Selective DPO's released difficulty scores."""

import itertools
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import JsonValue
from scipy.stats import rankdata

import audit_dpo.cache
import audit_dpo.config
import audit_dpo.log
import audit_dpo.train.config
from audit_dpo import ultrafeedback
from audit_dpo.analysis import config

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "analysis_agreement.json"
BINS = audit_dpo.config.RESULTS / "analysis_rank_bins.csv"


def seed_scores(order: pd.DataFrame) -> pd.DataFrame:
    """Return, by prompt_id, one column per seed (the mean of its checkpoint losses) and the learning_order."""
    seeds = sorted({m.group(1) for c in order.columns if (m := re.fullmatch(r"loss_step\d+_(seed\d+)", c))})
    scores = pd.DataFrame({seed: order.filter(regex=rf"^loss_step\d+_{seed}$").mean(axis=1) for seed in seeds})
    scores["learning_order"] = order["learning_order"]
    scores.index = order["prompt_id"].astype(str)
    return scores


def load_orders() -> dict[str, pd.DataFrame]:
    """Load each base model's released scores on our 60,679 pairs, one column per seed plus learning_order."""
    ours = pd.Index(ultrafeedback.load_ranked_pairs()["prompt_id"].astype(str))
    return {
        name: seed_scores(pd.read_csv(audit_dpo.config.INPUTS[pin].path, dtype={"prompt_id": str})).loc[ours]
        for name, pin in config.SELECTIVE_DPO_ORDERS.items()
    }


def tie_break(prompt_ids: pd.Index) -> np.ndarray:
    """Return each prompt_id's position in sorted order, the integer key that breaks score ties."""
    return np.argsort(np.argsort(prompt_ids.to_numpy(dtype=str), kind="stable"), kind="stable")


def most_difficult_half(score: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Mark the n // 2 highest scores, breaking ties by the id key so the cut is reproducible."""
    ranked = np.lexsort((ids, score))
    difficult = np.zeros(len(score), dtype=bool)
    difficult[ranked[len(score) - len(score) // 2 :]] = True
    return difficult


def agreement(ours: np.ndarray, theirs: np.ndarray, ids: np.ndarray) -> dict[str, float]:
    """Spearman's rho of two scores, and the overlap, Jaccard and Cohen's kappa of their most difficult halves."""
    a, b = most_difficult_half(ours, ids), most_difficult_half(theirs, ids)
    n, k, both = len(ids), int(a.sum()), int((a & b).sum())
    observed = (both + int((~a & ~b).sum())) / n
    expected = (k / n) ** 2 + (1 - k / n) ** 2
    return {
        "spearman": float(np.corrcoef(rankdata(ours), rankdata(theirs))[0, 1]),
        "overlap": both / k,
        "jaccard": both / int((a | b).sum()),
        "kappa": (observed - expected) / (1 - expected),
    }


def bootstrap_interval(ours: np.ndarray, theirs: np.ndarray, ids: np.ndarray) -> dict[str, list[float]]:
    """Return drawn_interval()'s intervals, kept in runs/cache/ for the same pairs, code and packages."""
    inputs = [f"{ours.dtype} {theirs.dtype} {ids.dtype}".encode(), ours.tobytes(), theirs.tobytes(), ids.tobytes()]
    return audit_dpo.cache.cached("agreement", inputs, lambda: drawn_interval(ours, theirs, ids))


def drawn_interval(ours: np.ndarray, theirs: np.ndarray, ids: np.ndarray) -> dict[str, list[float]]:
    """95% percentile interval of each statistic over pairs resampled with replacement, the same draws for all."""
    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    draws = (rng.integers(0, len(ids), len(ids)) for _ in range(config.BOOTSTRAP_REPLICATES))
    stats = [agreement(ours[i], theirs[i], ids[i]) for i in draws]
    return {key: [float(v) for v in np.percentile([s[key] for s in stats], [2.5, 97.5])] for key in stats[0]}


def rounded(stats: dict[str, float]) -> dict[str, JsonValue]:
    """Round every statistic to 4 decimals for the results file."""
    return {key: round(value, 4) for key, value in stats.items()}


def own_agreement(orders: dict[str, pd.DataFrame]) -> dict[str, JsonValue]:
    """Selective DPO's agreement with itself: seed against seed within a model, and model against model."""
    within: dict[str, JsonValue] = {}
    for name, scores in orders.items():
        ids = tie_break(scores.index)
        seeds = [c for c in scores.columns if c.startswith("seed")]
        within[name] = {
            f"{s}_vs_{t}": rounded(agreement(scores[s].to_numpy(), scores[t].to_numpy(), ids))
            for s, t in itertools.combinations(seeds, 2)
        }
    across: dict[str, JsonValue] = {}
    for (m, a), (o, b) in itertools.combinations(orders.items(), 2):
        joined = a.join(b, how="inner", lsuffix="_a", rsuffix="_b")
        ids = tie_break(joined.index)
        across[f"{m}_vs_{o}"] = {
            column: rounded(agreement(joined[f"{column}_a"].to_numpy(), joined[f"{column}_b"].to_numpy(), ids))
            for column in ("learning_order", "seed41")
        }
    return {"within_model": within, "across_models": across}


def matched(losses: pd.DataFrame, scores: pd.DataFrame, what: str) -> pd.DataFrame:
    """Join our per-pair losses to one order's scores, stopping if any of our pairs is missing there."""
    joined = losses.set_index(losses["prompt_id"].astype(str)).join(scores, how="inner", validate="1:1")
    if len(joined) != len(losses):
        raise SystemExit(f"{what}: only {len(joined)} of {len(losses)} pairs are in Selective DPO's scores")
    return joined


def spearman_within_step_bins(joined: pd.DataFrame) -> float:
    """Mean Spearman's rho inside 10 equal bins of training step, for a loss recorded while the model trained."""
    bins = pd.qcut(joined["step"], 10, labels=False, duplicates="drop")
    rhos = [np.corrcoef(rankdata(g["dpo_loss"]), rankdata(g["learning_order"]))[0, 1] for _, g in joined.groupby(bins)]
    return round(float(np.mean(rhos)), 4)


def compare(losses: pd.DataFrame, name: str, scores: pd.DataFrame, what: str, online: bool) -> dict[str, JsonValue]:
    """Agreement of our losses with one base model's order: its learning_order, its single seeds, and an interval."""
    joined = matched(losses, scores, what)
    ours, ids = joined["dpo_loss"].to_numpy(), tie_break(joined.index)
    seeds = [agreement(ours, joined[c].to_numpy(), ids) for c in scores.columns if c.startswith("seed")]
    result: dict[str, JsonValue] = {
        "vs_learning_order": rounded(agreement(ours, joined["learning_order"].to_numpy(), ids)),
        "vs_single_seeds_range": {
            k: [round(min(s[k] for s in seeds), 4), round(max(s[k] for s in seeds), 4)] for k in seeds[0]
        },
    }
    if name == config.PRIMARY_ORDER:
        result["vs_learning_order_95ci"] = {
            k: [round(v, 4) for v in pair]
            for k, pair in bootstrap_interval(ours, joined["learning_order"].to_numpy(), ids).items()
        }
        if online:
            result["spearman_within_step_bins"] = spearman_within_step_bins(joined)
    return result


def our_runs(root: Path, orders: dict[str, pd.DataFrame]) -> dict[str, JsonValue]:
    """Compare every per-pair loss file pulled from the GPU hosts with every Selective DPO order."""
    report: dict[str, JsonValue] = {}
    for model, (source, relative) in itertools.product(
        audit_dpo.config.TRAINED_MODELS, audit_dpo.train.config.PER_PAIR_LOSSES.items()
    ):
        path = root / model / relative
        if not path.exists():
            logger.info("not pulled yet: %s/%s", model, relative)
            continue
        losses = pd.read_parquet(path)
        what = f"{model} {source}"
        report[what] = {"n_pairs": len(losses)} | {
            name: compare(losses, name, scores, what, online=source.startswith("online"))
            for name, scores in orders.items()
        }
    return report


def rank_bins(joined: pd.DataFrame) -> pd.DataFrame:
    """Return per 2% bin of Selective DPO's ranking its pairs and the quartiles of their percentile in our ranking."""
    percentiles = joined[["learning_order", "dpo_loss"]].rank(pct=True) * 100  # 0 is the easiest, as a low loss is easy
    pct_lo = (np.floor(percentiles.learning_order.clip(upper=99.999) / 2) * 2).astype(int).rename("pct_lo")
    ours = percentiles.dpo_loss.groupby(pct_lo)
    quartiles = {"q25": ours.quantile(0.25), "median": ours.median(), "q75": ours.quantile(0.75)}
    return pd.DataFrame({"pairs": ours.size(), **quartiles}).reset_index()


def bins_text(root: Path, scores: pd.DataFrame) -> str:
    """Return results/analysis_rank_bins.csv's text: each pulled model's PRIMARY_LOSSES binned along one order."""
    relative = audit_dpo.train.config.PER_PAIR_LOSSES[config.PRIMARY_LOSSES]
    paths = {model: root / model / relative for model in audit_dpo.config.TRAINED_MODELS}
    tables = {m: rank_bins(matched(pd.read_parquet(p), scores, m)) for m, p in paths.items() if p.exists()}
    rows = pd.concat(tables, names=["model", None]).reset_index(level="model")
    return rows.to_csv(index=False, lineterminator="\n")  # unrounded, as the figure plots them


def outputs(root: Path) -> dict[Path, str]:
    """Return the agreement report's and the rank bins' texts: Selective DPO's own agreement, then ours against it."""
    orders = load_orders()
    report = {"selective_dpo_own_agreement": own_agreement(orders), "our_runs": our_runs(root, orders)}
    return {
        OUT: json.dumps(report, indent=1, ensure_ascii=False) + "\n",
        BINS: bins_text(root, orders[config.PRIMARY_ORDER]),
    }


def main() -> None:
    """Write the agreement report and the rank bins to results/, unless no per-pair losses are pulled into runs/."""
    root, losses = audit_dpo.config.RUNS_DIR, audit_dpo.train.config.PER_PAIR_LOSSES.values()
    if not any((root / model / relative).exists() for model in audit_dpo.config.TRAINED_MODELS for relative in losses):
        raise SystemExit("agreement: no per-pair losses pulled into runs/ yet; make reproduce reads the published ones")
    for path, text in outputs(root).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        logger.info("wrote %s", path.relative_to(audit_dpo.config.REPO_ROOT).as_posix())


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
