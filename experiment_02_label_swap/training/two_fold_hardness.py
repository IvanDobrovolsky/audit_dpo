"""Selective DPO 2-fold held-out DPO scoring on Qwen3-0.6B-SFT to compare its hardness order against Selective DPO.

Implements the 2-fold held-out validation-loss scoring protocol of Selective DPO (Gao et al., ICML 2025,
https://github.com/glorgao/SelectiveDPO, Apache-2.0) on top of our ``PairLoggingDPOTrainer`` using a deterministic
SHA-256 split of ``prompt_id``.
"""

import gc
import hashlib
import logging
import time
from pathlib import Path

import common
import config
import pair_dpo
import pair_metrics
import pandas as pd
import torch
from datasets import Dataset, load_dataset

logger = logging.getLogger(__name__)


def split_two_folds(dataset: Dataset, seed: int) -> tuple[list[int], list[int]]:
    """Split a dataset into two balanced deterministic folds by SHA-256 rank of prompt_id."""
    order = sorted(
        range(len(dataset)),
        key=lambda i: hashlib.sha256(f"two-fold|{seed}|{dataset[i]['prompt_id']}".encode()).hexdigest(),
    )
    half = len(order) // 2
    return sorted(order[:half]), sorted(order[half:])


def _score_fold(
    fold_name: str,
    seed: int,
    train_ds: Dataset,
    heldout_ds: Dataset,
    folder: Path,
    *,
    sft_source: str,
    sft_rev: str | None,
    batch_size: int,
    grad_accum: int,
    precompute_ref: bool,
    use_wandb: bool,
    ref_cache_path: Path,
) -> pd.DataFrame:
    """Train DPO on one fold and return exact per-pair DPO losses on the complementary held-out fold."""
    common.set_deterministic(seed)
    cached_train = pair_dpo.lookup_cached_ref_logps(ref_cache_path, train_ds)
    cached_eval = pair_dpo.lookup_cached_ref_logps(ref_cache_path, heldout_ds)
    tokenizer = common.load_tokenizer(sft_source, sft_rev)
    model = common.load_model(sft_source, sft_rev, fp32_weights=True)
    has_cache = cached_train is not None and cached_eval is not None
    ref_model = None if has_cache else common.load_model(sft_source, sft_rev, fp32_weights=True)
    args = pair_dpo.build_dpo_config(
        str(folder / f"tmp_{fold_name}"),
        seed,
        batch_size=batch_size,
        grad_accum=grad_accum,
        eval_steps=0,
        save_steps=config.DPO_SAVE_STEPS,
        logging_steps=config.DPO_LOGGING_STEPS,
        precompute_ref=precompute_ref,
        run_name=f"{config.MODEL_SLUG}-{fold_name}-seed{seed}",
        use_wandb=use_wandb,
    )
    trainer = pair_dpo.build_dpo_trainer(
        model,
        ref_model,
        tokenizer,
        train_ds,
        heldout_ds,
        args,
        [common.JsonlLogCallback(folder / f"train_log_{fold_name}.jsonl")],
        cached_train_ref=cached_train,
        cached_eval_ref=cached_eval,
    )
    logger.info(
        "hardness %s: training on %s pairs, scoring %s held-out pairs", fold_name, len(train_ds), len(heldout_ds)
    )
    resume = common.latest_checkpoint(folder / f"tmp_{fold_name}")
    trainer.train(resume_from_checkpoint=resume)
    trainer.reset_pair_records("eval")
    trainer.evaluate()
    scored = trainer.pair_table("eval").assign(fold=fold_name)
    common.finish_wandb()
    del trainer, model, ref_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scored


def run_two_fold_hardness(
    seed: int,
    full_ds: Dataset,
    *,
    dataset_repo: str,
    dataset_revision: str,
    out_dir: Path | None = None,
    batch_size: int = config.DPO_BATCH_SIZE,
    grad_accum: int = config.DPO_GRAD_ACCUM,
    precompute_ref: bool = True,
    use_wandb: bool = True,
) -> Path:
    """Run 2-fold held-out DPO scoring on full_dpo and save pair_losses_heldout.parquet (no weights kept)."""
    folder = common.run_dir("hardness_2fold", seed, out_dir)
    if common.is_done(folder):
        logger.info("hardness_2fold seed%s: already done at %s; skipping", seed, folder)
        return folder
    t0 = time.monotonic()
    sft_source, sft_rev = common.sft_model_source(seed, out_dir)
    ref_cache = common.run_dir(pair_dpo.REF_CACHE, seed, out_dir) / "train.parquet"
    fold0_idx, fold1_idx = split_two_folds(full_ds, seed)
    fold0, fold1 = full_ds.select(fold0_idx), full_ds.select(fold1_idx)
    scored = []
    for fold_name, train_part, heldout_part in (
        ("fold0_trains_fold1_scored", fold0, fold1),
        ("fold1_trains_fold0_scored", fold1, fold0),
    ):
        path = folder / f"pair_losses_{fold_name}.parquet"  # written as soon as the fold is scored
        if not path.exists():
            table = _score_fold(
                fold_name,
                seed,
                train_part,
                heldout_part,
                folder,
                sft_source=sft_source,
                sft_rev=sft_rev,
                batch_size=batch_size,
                grad_accum=grad_accum,
                precompute_ref=precompute_ref,
                use_wandb=use_wandb,
                ref_cache_path=ref_cache,
            )
            pair_metrics.check_one_row_per_pair(table, list(heldout_part["prompt_id"]), f"hardness {fold_name}")
            folder.mkdir(parents=True, exist_ok=True)
            table.to_parquet(path, index=False)
            common.cleanup_checkpoints(folder / f"tmp_{fold_name}")
        scored.append(pd.read_parquet(path))
    combined = pd.concat(scored, ignore_index=True).sort_values("prompt_id").reset_index(drop=True)
    combined.to_parquet(folder / "pair_losses_heldout.parquet", index=False)
    elapsed_s = round(time.monotonic() - t0, 1)
    common.write_json(
        folder / "manifest.json",
        common.runtime_metadata(
            seed,
            {
                "stage": "hardness_2fold",
                "sft_source": sft_source,
                "sft_revision": sft_rev,
                "dataset_repo": dataset_repo,
                "dataset_revision": dataset_revision,
                "n_pairs": len(combined),
                "mean_heldout_loss": round(float(combined["dpo_loss"].mean()), 6),
                "elapsed_s": elapsed_s,
            },
        ),
    )
    common.mark_done(folder, {"stage": "hardness_2fold", "n_pairs": len(combined), "elapsed_s": elapsed_s})
    logger.info("hardness_2fold seed%s: scored %s pairs in %.1fs", seed, len(combined), elapsed_s)
    return folder


def main() -> None:
    """Run 2-fold held-out hardness scoring on full_dpo for every seed in config.SEEDS."""
    pointer = common.load_dataset_pointer()
    repo, revision = str(pointer["repo"]), str(pointer["revision"])
    full_ds = load_dataset(repo, config.HARDNESS_METHOD, revision=revision, split="train")
    for seed in config.SEEDS:
        run_two_fold_hardness(seed, full_ds, dataset_repo=repo, dataset_revision=revision)


if __name__ == "__main__":
    common.setup_logging()
    main()
