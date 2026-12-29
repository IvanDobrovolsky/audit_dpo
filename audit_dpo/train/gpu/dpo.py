"""Train the DPO methods from the shared SFT checkpoint and save per-pair DPO log-losses and log-ratio stats."""

import gc
import json
import logging
import sys
import time
from pathlib import Path

import common
import config
import pair_dpo
import pair_metrics
import pandas as pd
import publish_dpo
import torch
from datasets import Dataset, load_dataset

logger = logging.getLogger(__name__)


def _eval_curve_from_history(history: list[dict[str, object]]) -> list[dict[str, float | int | str]]:
    """Extract evaluation checkpoints from Trainer.state.log_history for val_metrics.json."""
    curve: list[dict[str, float | int | str]] = []
    for row in history:
        if "eval_loss" in row:
            curve.append(
                {
                    k: v
                    for k, v in row.items()
                    if isinstance(v, int | float | str) and (k == "step" or k.startswith("eval_"))
                }
            )
    return curve


def _write_arm_outputs(
    folder: Path,
    seed: int,
    train_pairs: object,
    val_pairs: object,
    val_summary: dict[str, object],
    manifest: dict[str, object],
) -> None:
    """Write per-pair Parquet tables, val_metrics.json, manifest.json and done.json for a finished DPO arm."""
    folder.mkdir(parents=True, exist_ok=True)
    train_pairs.to_parquet(folder / "pair_losses_train.parquet", index=False)
    val_pairs.to_parquet(folder / "pair_losses_val.parquet", index=False)
    common.write_json(folder / "val_metrics.json", val_summary)
    common.write_json(folder / "manifest.json", common.runtime_metadata(seed, manifest))
    common.mark_done(
        folder,
        {
            "stage": "dpo",
            "method": manifest["method"],
            "elapsed_s": manifest["elapsed_s"],
            "val_dpo_loss": val_summary.get("mean_dpo_loss"),
            "val_accuracy": val_summary.get("reward_accuracy"),
        },
    )


def _pair_tables(
    trainer: pair_dpo.PairLoggingDPOTrainer, method: str, train_ds: Dataset, eval_ds: Dataset
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the per-pair train rows and a fresh validation pass, stopping unless each covers every pair once."""
    train_pairs = trainer.pair_table("train")
    trainer.reset_pair_records("eval")
    trainer.evaluate()
    val_pairs = trainer.pair_table("eval")
    pair_metrics.check_one_row_per_pair(train_pairs, list(train_ds["prompt_id"]), f"{method} train")
    pair_metrics.check_one_row_per_pair(val_pairs, list(eval_ds["prompt_id"]), f"{method} validation")
    return train_pairs, val_pairs


def _publish_and_finish_wandb(
    method: str,
    seed: int,
    folder: Path,
    manifest: dict[str, object],
    *,
    out_dir: Path | None,
    publish: bool,
) -> None:
    """Upload the finished arm to Hugging Face (if enabled), log its ref to W&B, and close the W&B run."""
    if publish:
        try:
            published = publish_dpo.maybe_publish_arm(method, seed, folder, out_dir=out_dir)
            if published is not None:
                manifest["checkpoint_hf_repo"], manifest["checkpoint_hf_revision"] = published
                common.write_json(folder / "manifest.json", common.runtime_metadata(seed, manifest))
                pair_dpo.log_wandb_checkpoint_ref(method, seed, *published)
        except Exception as error:  # one failed upload must not stop the other arms
            logger.warning(
                "%s seed%s: Hugging Face upload or W&B reference failed (python publish_dpo.py %s uploads it): %s: %s",
                method,
                seed,
                config.MODEL_SLUG,
                type(error).__name__,
                error,
            )
    common.finish_wandb()


def run_dpo_arm(
    method: str,
    seed: int,
    train_ds: Dataset,
    eval_ds: Dataset,
    *,
    dataset_repo: str,
    dataset_revision: str,
    out_dir: Path | None = None,
    batch_size: int = config.DPO_BATCH_SIZE,
    grad_accum: int = config.DPO_GRAD_ACCUM,
    eval_steps: int = config.DPO_EVAL_STEPS,
    save_steps: int = config.DPO_SAVE_STEPS,
    logging_steps: int = config.DPO_LOGGING_STEPS,
    precompute_ref: bool = True,
    use_wandb: bool = True,
    publish: bool = True,
) -> Path:
    """Train one DPO arm and write weights, train_log.jsonl, pair_losses_{train,val}.parquet, val_metrics and done."""
    folder = common.run_dir(method, seed, out_dir)
    if common.is_done(folder):
        logger.info("%s seed%s: already done at %s; skipping", method, seed, folder)
        return folder
    t0 = time.monotonic()
    common.set_deterministic(seed)
    sft_source, sft_rev = common.sft_model_source(seed, out_dir)
    ref_dir = common.run_dir(pair_dpo.REF_CACHE, seed, out_dir)
    cached_train = pair_dpo.lookup_cached_ref_logps(ref_dir / "train.parquet", train_ds)
    cached_eval = pair_dpo.lookup_cached_ref_logps(ref_dir / "val.parquet", eval_ds)
    has_cache = cached_train is not None and cached_eval is not None
    if not has_cache and method != config.HARDNESS_METHOD:  # every method shares Full DPO's reference log-probs
        raise SystemExit(f"dpo: no reference log-probs for {method} in {ref_dir}; run ref_cache.py first")
    tokenizer = common.load_tokenizer(sft_source, sft_rev)
    model = common.load_model(sft_source, sft_rev, fp32_weights=True)
    ref_model = None if has_cache else common.load_model(sft_source, sft_rev, fp32_weights=True)
    args = pair_dpo.build_dpo_config(
        str(folder / "trainer_tmp"),
        seed,
        batch_size=batch_size,
        grad_accum=grad_accum,
        eval_steps=eval_steps,
        save_steps=save_steps,
        logging_steps=logging_steps,
        precompute_ref=precompute_ref,
        run_name=f"{config.MODEL_SLUG}-{method}-seed{seed}",
        use_wandb=use_wandb,
    )
    trainer = pair_dpo.build_dpo_trainer(
        model,
        ref_model,
        tokenizer,
        train_ds,
        eval_ds,
        args,
        [common.JsonlLogCallback(folder / "train_log.jsonl")],
        cached_train_ref=cached_train,
        cached_eval_ref=cached_eval,
    )
    logger.info(
        "%s seed%s: training on %s pairs (val %s) from %s (ref_cache=%s)",
        method,
        seed,
        len(train_ds),
        len(eval_ds),
        sft_source,
        cached_train is not None,
    )
    resume = common.latest_checkpoint(folder / "trainer_tmp")
    trainer.restore_train_rows(resume)
    trainer.train(resume_from_checkpoint=resume)
    train_pairs, val_pairs = _pair_tables(trainer, method, train_ds, eval_ds)
    if method == config.HARDNESS_METHOD:
        pair_dpo.save_ref_logps_cache(ref_dir / "train.parquet", train_ds, train_pairs)
        pair_dpo.save_ref_logps_cache(ref_dir / "val.parquet", eval_ds, val_pairs)
    curve = _eval_curve_from_history(list(trainer.state.log_history))
    val_summary = pair_metrics.summarize_val_pairs(val_pairs, curve, beta=config.DPO_BETA)
    pair_dpo.log_wandb_val_summary(val_pairs, val_summary)
    common.save_weights_only(trainer.model, tokenizer, folder)
    elapsed_s = round(time.monotonic() - t0, 1)
    manifest = {
        "stage": "dpo",
        "method": method,
        "sft_source": sft_source,
        "sft_revision": sft_rev,
        "dataset_repo": dataset_repo,
        "dataset_revision": dataset_revision,
        "n_train": len(train_ds),
        "n_eval": len(eval_ds),
        "n_train_logged": len(train_pairs),
        "n_val_logged": len(val_pairs),
        "beta": config.DPO_BETA,
        "lr": config.DPO_LR,
        "max_length": config.MAX_LENGTH,
        "effective_batch_size": batch_size * grad_accum,
        "ref_cache": ref_cache_source(ref_dir) if has_cache else None,  # None: computed in this run
        "train_loss": round(float(train_pairs["dpo_loss"].mean()), 6),  # every pair, also those before a resume
        "elapsed_s": elapsed_s,
    }
    _write_arm_outputs(folder, seed, train_pairs, val_pairs, val_summary, manifest)
    common.cleanup_checkpoints(folder / "trainer_tmp")
    _publish_and_finish_wandb(method, seed, folder, manifest, out_dir=out_dir, publish=publish)
    logger.info(
        "%s seed%s: done in %.1fs (val_loss=%s, acc=%s, train_pairs=%s)",
        method,
        seed,
        elapsed_s,
        val_summary.get("mean_dpo_loss"),
        val_summary.get("reward_accuracy"),
        len(train_pairs),
    )
    del trainer, model, ref_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return folder


def ordered_methods(methods: list[str]) -> list[str]:
    """Return DPO methods with full_dpo first (builds ref cache), selective_dpo second, then the rest in order."""
    priority = [m for m in ("full_dpo", "selective_dpo") if m in methods]
    return priority + [m for m in methods if m not in priority]


def ref_cache_source(ref_dir: Path) -> str:
    """Return the run the cached reference log-probs came from: the published one ref_cache.py names, or this host's."""
    source = ref_dir / "source.json"
    if not source.is_file():
        return f"this host's {config.HARDNESS_METHOD} run"
    record = json.loads(source.read_text(encoding="utf-8"))
    return f"{record['repo']}@{record['revision']}"


def chosen_methods(pointer: dict[str, object]) -> list[str]:
    """Return the methods named after the model, else all of its own; stop where that would replace published runs."""
    named, methods = [arg for arg in sys.argv[1:] if arg not in config.MODELS], common.model_methods(pointer)
    if unknown := sorted(set(named) - set(methods)):
        raise SystemExit(f"dpo: unknown methods {unknown}; choose from {methods}")
    common.check_methods("dpo", named)
    return ordered_methods(named or methods)


def main() -> None:
    """Run DPO for the methods named after the model (dpo.py qwen3-1.7b audit_dpo), or every one in dataset.json."""
    pointer = common.load_dataset_pointer()
    repo, revision = str(pointer["repo"]), str(pointer["revision"])
    methods = chosen_methods(pointer)
    for seed in config.SEEDS:
        for method in methods:
            ds = load_dataset(repo, method, revision=revision)
            run_dpo_arm(method, seed, ds["train"], ds["validation"], dataset_repo=repo, dataset_revision=revision)


if __name__ == "__main__":
    common.setup_logging()
    main()
