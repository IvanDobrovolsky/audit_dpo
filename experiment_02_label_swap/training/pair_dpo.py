"""TRL DPOTrainer subclass and collator that record exact per-pair DPO log-loss, log-probs, and token lengths.

Builds on Hugging Face TRL's ``DPOTrainer`` and ``DataCollatorForPreference`` (Apache-2.0,
https://github.com/huggingface/trl). Modifications: (1) preserve integer ``pair_idx`` through collation so every
example maps back to its UltraFeedback ``prompt_id``; (2) intercept ``get_batch_loss_metrics`` and ``dpo_loss`` to
record per-pair losses, policy/reference log-probs, rewards, completion token lengths, and rich W&B metrics without
altering TRL's math; (3) cache and reuse shared SFT reference log-probabilities across all DPO arms and folds.
"""

import hashlib
import logging
from pathlib import Path

import common
import config
import numpy as np
import pair_metrics
import pandas as pd
import torch
from datasets import Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from trl import DPOConfig, DPOTrainer
from trl.trainer.dpo_trainer import DataCollatorForPreference

logger = logging.getLogger(__name__)

RAW_TEXT_COLUMNS = ("prompt_id", "prompt", "chosen", "rejected")
TRAIN_ROWS_FILE = "pair_rows_train.parquet"  # saved in every checkpoint so a resumed run keeps its earlier pairs
REF_CACHE = "ref_logps_fp32"  # reference log-probs from fp32 weights; an older cache (bf16 weights) is never read


class IndexedPreferenceCollator(DataCollatorForPreference):
    """DataCollatorForPreference that preserves integer pair_idx alongside TRL's padded preference tensors."""

    def torch_call(self, examples: list[dict[str, object]]) -> dict[str, torch.Tensor]:
        """Collate preference tensors and re-attach pair_idx as a 1D long tensor when present."""
        indices = [ex["pair_idx"] for ex in examples if "pair_idx" in ex]
        cleaned = [{k: v for k, v in ex.items() if k != "pair_idx"} for ex in examples]
        batch = super().torch_call(cleaned)
        if len(indices) == len(examples):
            batch["pair_idx"] = torch.tensor(indices, dtype=torch.long)
        return batch


def _completion_lengths(batch: dict[str, torch.Tensor], key: str, pad_id: int) -> list[int]:
    """Return non-padding completion token counts for chosen or rejected sequences in a collated batch."""
    mask_key = f"{key}_attention_mask"
    if mask_key in batch:
        return batch[mask_key].sum(dim=1).detach().cpu().tolist()
    ids_key = f"{key}_input_ids"
    if ids_key in batch:
        return (batch[ids_key] != pad_id).sum(dim=1).detach().cpu().tolist()
    return []


def _resolve_prompt_ids(dataset: Dataset, raw_prompt_ids: list[str]) -> list[str]:
    """Return prompt_id strings aligned row-for-row with a tokenized dataset."""
    if "prompt_id" in dataset.column_names:
        return [str(pid) for pid in dataset["prompt_id"]]
    if len(dataset) != len(raw_prompt_ids):
        raise RuntimeError(f"tokenized length {len(dataset)} differs from raw length {len(raw_prompt_ids)}")
    return [str(pid) for pid in raw_prompt_ids]


def _attach_pair_indices(dataset: Dataset | None, raw_prompt_ids: list[str] | None) -> tuple[Dataset | None, list[str]]:
    """Replace string prompt_id with integer pair_idx on a tokenized TRL dataset and return the id lookup list."""
    if dataset is None or raw_prompt_ids is None:
        return dataset, []
    lookup = _resolve_prompt_ids(dataset, raw_prompt_ids)
    drop = [col for col in (*RAW_TEXT_COLUMNS, "pair_idx") if col in dataset.column_names]
    if drop:
        dataset = dataset.remove_columns(drop)
    return dataset.add_column("pair_idx", list(range(len(lookup)))), lookup


def _text_sha(turns: object) -> str:
    """Return a short SHA-256 digest of a conversational completion for swap-safe ref-logp lookup."""
    if isinstance(turns, list) and turns and isinstance(turns[0], dict):
        text = str(turns[0].get("content", ""))
    else:
        text = str(turns)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _pair_fingerprints(dataset: Dataset) -> pd.DataFrame:
    """Return prompt_id, chosen_sha, rejected_sha aligned with a raw conversational preference dataset."""
    return pd.DataFrame(
        {
            "prompt_id": [str(x) for x in dataset["prompt_id"]],
            "chosen_sha": [_text_sha(x) for x in dataset["chosen"]],
            "rejected_sha": [_text_sha(x) for x in dataset["rejected"]],
        }
    )


def save_ref_logps_cache(cache_path: Path, raw_dataset: Dataset, pair_df: pd.DataFrame) -> None:
    """Persist per-pair reference log-probs keyed by prompt_id and completion hashes for reuse across arms."""
    if cache_path.exists() or pair_df.empty:
        return
    fp = _pair_fingerprints(raw_dataset).drop_duplicates("prompt_id")
    ref = pair_df.drop_duplicates("prompt_id")[["prompt_id", "ref_chosen_logp", "ref_rejected_logp"]]
    merged = fp.merge(ref, on="prompt_id", how="inner", validate="1:1")
    if len(merged) != len(fp):
        logger.warning("ref cache %s incomplete (%s/%s); skipping write", cache_path, len(merged), len(fp))
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(cache_path, index=False)
    logger.info("saved shared ref log-probs cache (%s pairs) to %s", len(merged), cache_path)


def lookup_cached_ref_logps(cache_path: Path, raw_dataset: Dataset) -> tuple[list[float], list[float]] | None:
    """Return (ref_chosen_logps, ref_rejected_logps) from cache, swapping automatically on flipped pairs."""
    if not cache_path.exists():
        return None
    cache = pd.read_parquet(cache_path).set_index("prompt_id")
    fp = _pair_fingerprints(raw_dataset)
    if not fp["prompt_id"].isin(cache.index).all():
        return None
    ref_chosen: list[float] = []
    ref_rejected: list[float] = []
    for pid, c_sha, r_sha in zip(fp["prompt_id"], fp["chosen_sha"], fp["rejected_sha"], strict=True):
        row = cache.loc[pid]
        if c_sha == row["chosen_sha"] and r_sha == row["rejected_sha"]:
            ref_chosen.append(float(row["ref_chosen_logp"]))
            ref_rejected.append(float(row["ref_rejected_logp"]))
        elif c_sha == row["rejected_sha"] and r_sha == row["chosen_sha"]:
            ref_chosen.append(float(row["ref_rejected_logp"]))
            ref_rejected.append(float(row["ref_chosen_logp"]))
        else:
            return None
    logger.info("loaded cached ref log-probs for %s pairs from %s", len(ref_chosen), cache_path)
    return ref_chosen, ref_rejected


def log_wandb_val_summary(val_pairs: pd.DataFrame, val_summary: dict[str, object]) -> None:
    """Log rich end-of-arm validation histograms, KL-by-length table, and all summary scalars to active W&B run."""
    try:
        import wandb
    except ImportError:
        return
    if wandb.run is None or val_pairs.empty:
        return
    c_shift = (val_pairs["policy_chosen_logp"] - val_pairs["ref_chosen_logp"]).to_numpy(dtype=np.float64)
    r_shift = (val_pairs["policy_rejected_logp"] - val_pairs["ref_rejected_logp"]).to_numpy(dtype=np.float64)
    c_tok = np.maximum(val_pairs["chosen_tokens"].to_numpy(dtype=np.float64), 1.0)
    r_tok = np.maximum(val_pairs["rejected_tokens"].to_numpy(dtype=np.float64), 1.0)
    margin_pt = config.DPO_BETA * (c_shift / c_tok - r_shift / r_tok)
    payload: dict[str, object] = {
        "val_final/pair_dpo_loss_hist": wandb.Histogram(val_pairs["dpo_loss"].to_numpy()),
        "val_final/pair_margin_hist": wandb.Histogram(val_pairs["margin"].to_numpy()),
        "val_final/pair_margin_per_tok_hist": wandb.Histogram(margin_pt),
        "val_final/pair_chosen_kl_hist": wandb.Histogram(c_shift),
        "val_final/pair_rejected_kl_hist": wandb.Histogram(r_shift),
        "val_final/pair_chosen_nll_delta_hist": wandb.Histogram(-c_shift / c_tok),
    }
    scalars = {
        f"val_final/{k}": float(v)
        for k, v in val_summary.items()
        if isinstance(v, int | float) and not isinstance(v, bool)
    }
    payload.update(scalars)
    kl_rows = val_summary.get("kl_by_length", [])
    if isinstance(kl_rows, list) and kl_rows:
        cols = list(kl_rows[0].keys())
        payload["val_final/kl_by_length"] = wandb.Table(columns=cols, data=[[r[c] for c in cols] for r in kl_rows])
    wandb.log(payload)


def log_wandb_checkpoint_ref(method: str, seed: int, repo_id: str, revision: str) -> None:
    """Record a published Hugging Face checkpoint revision and reference artifact on the active W&B run."""
    try:
        import wandb
    except ImportError:
        return
    if wandb.run is None:
        return
    url = f"https://huggingface.co/{repo_id}/tree/{revision}"
    wandb.run.summary["val_final/checkpoint_hf_repo"] = repo_id
    wandb.run.summary["val_final/checkpoint_hf_revision"] = revision
    wandb.run.summary["val_final/checkpoint_hf_url"] = url
    artifact = wandb.Artifact(
        name=f"{config.MODEL_SLUG}-{method}-seed{seed}",
        type="model",
        metadata={"repo": repo_id, "revision": revision, "method": method, "seed": seed},
    )
    artifact.add_reference(url, name="hf_checkpoint")
    wandb.run.log_artifact(artifact)


class PairLoggingDPOTrainer(DPOTrainer):
    """DPOTrainer that captures per-pair DPO loss, log-probs, rewards, completion lengths, and rich W&B metrics."""

    def __init__(
        self,
        *args: object,
        train_prompt_ids: list[str] | None = None,
        eval_prompt_ids: list[str] | None = None,
        cached_train_ref: tuple[list[float], list[float]] | None = None,
        cached_eval_ref: tuple[list[float], list[float]] | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.train_dataset, self._train_lookup = _attach_pair_indices(self.train_dataset, train_prompt_ids)
        self.eval_dataset, self._eval_lookup = _attach_pair_indices(self.eval_dataset, eval_prompt_ids)
        if cached_train_ref is not None and self.train_dataset is not None:
            self.train_dataset = self.train_dataset.add_column("ref_chosen_logps", cached_train_ref[0])
            self.train_dataset = self.train_dataset.add_column("ref_rejected_logps", cached_train_ref[1])
            self._precomputed_train_ref_log_probs = True
        if cached_eval_ref is not None and self.eval_dataset is not None:
            self.eval_dataset = self.eval_dataset.add_column("ref_chosen_logps", cached_eval_ref[0])
            self.eval_dataset = self.eval_dataset.add_column("ref_rejected_logps", cached_eval_ref[1])
            self._precomputed_eval_ref_log_probs = True
        self._health = common.health_tracker(
            mode="dpo", base_lr=float(self.args.learning_rate), max_grad_norm=float(self.args.max_grad_norm or 1.0)
        )
        self._batch_ctx: tuple[str, list[int], list[int], list[int]] | None = None
        self._last_batch_rows: list[dict[str, float | int | str]] = []
        self._pair_records: dict[str, list[dict[str, float | int | str]]] = {"train": [], "eval": []}

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """Merge TRL DPO stored metrics, enrich with health/gap diagnostics, and forward to Trainer.log."""
        train_eval = "train" if "loss" in logs else "eval"
        for key, vals in self._stored_metrics[train_eval].items():
            logs[key] = torch.tensor(vals).mean().item()
        del self._stored_metrics[train_eval]
        self._health.enrich(logs, int(getattr(self.state, "global_step", 0)))
        super(DPOTrainer, self).log(logs, start_time)

    def reset_pair_records(self, split: str) -> None:
        """Clear accumulated per-pair records for ``split`` (useful before a dedicated final eval pass)."""
        self._pair_records[split] = []

    def _save_checkpoint(self, model: PreTrainedModel, trial: object) -> None:
        """Save the checkpoint together with the train rows recorded so far."""
        super()._save_checkpoint(model, trial)
        folder = Path(self._get_output_dir(trial)) / f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        self.pair_table("train").to_parquet(folder / TRAIN_ROWS_FILE, index=False)

    def restore_train_rows(self, checkpoint: str | None) -> None:
        """Reload the train rows saved with checkpoint, so resuming from it keeps the pairs seen before it."""
        if checkpoint is None:
            return
        path = Path(checkpoint) / TRAIN_ROWS_FILE
        if not path.exists():
            raise SystemExit(f"pair_dpo: {path} is missing, so resuming would lose the pairs seen before it")
        self._pair_records["train"] = pd.read_parquet(path).to_dict("records")
        logger.info("restored %s train rows from %s", len(self._pair_records["train"]), path)

    def pair_table(self, split: str) -> pd.DataFrame:
        """Return all recorded per-pair stats for ``split`` as a normalized DataFrame."""
        return pair_metrics.pair_dataframe(self._pair_records[split])

    def get_batch_loss_metrics(
        self, model: PreTrainedModel, batch: dict[str, torch.Tensor], train_eval: str = "train"
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Stash batch pair_idx and completion lengths, delegate to TRL, and attach rich KL/loss/length metrics."""
        pair_idx = batch["pair_idx"].detach().cpu().tolist() if "pair_idx" in batch else []
        pad_id = int(getattr(self.processing_class, "pad_token_id", 0) or 0)
        chosen_tok = _completion_lengths(batch, "chosen", pad_id)
        rejected_tok = _completion_lengths(batch, "rejected", pad_id)
        clean_batch = {k: v for k, v in batch.items() if k != "pair_idx"}
        self._batch_ctx = (train_eval, pair_idx, chosen_tok, rejected_tok)
        self._last_batch_rows = []
        try:
            loss, metrics = super().get_batch_loss_metrics(model, clean_batch, train_eval=train_eval)
            prefix = "eval_" if train_eval == "eval" else ""
            metrics.update(pair_metrics.extra_batch_metrics(self._last_batch_rows, prefix, float(self.beta)))
            return loss, metrics
        finally:
            self._batch_ctx = None
            self._last_batch_rows = []

    def dpo_loss(
        self,
        chosen_logps: torch.Tensor,
        rejected_logps: torch.Tensor,
        ref_chosen_logps: torch.Tensor,
        ref_rejected_logps: torch.Tensor,
        *args: object,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute standard TRL DPO loss and append each pair's scalar loss and log-probs to the log buffer."""
        losses, chosen_rewards, rejected_rewards = super().dpo_loss(
            chosen_logps, rejected_logps, ref_chosen_logps, ref_rejected_logps, *args, **kwargs
        )
        if self._batch_ctx is not None:
            self._record_batch(
                losses,
                chosen_rewards,
                rejected_rewards,
                chosen_logps,
                rejected_logps,
                ref_chosen_logps,
                ref_rejected_logps,
            )
        return losses, chosen_rewards, rejected_rewards

    def _record_batch(
        self,
        losses: torch.Tensor,
        chosen_rewards: torch.Tensor,
        rejected_rewards: torch.Tensor,
        chosen_logps: torch.Tensor,
        rejected_logps: torch.Tensor,
        ref_chosen_logps: torch.Tensor,
        ref_rejected_logps: torch.Tensor,
    ) -> None:
        """Detach per-pair tensors from the current batch and append them keyed by prompt_id."""
        assert self._batch_ctx is not None
        split, pair_idx, chosen_tok, rejected_tok = self._batch_ctx
        lookup = self._train_lookup if split == "train" else self._eval_lookup
        step = int(getattr(self.state, "global_step", 0))
        vals = [
            t.detach().float().cpu().tolist()
            for t in (
                losses,
                chosen_logps,
                rejected_logps,
                ref_chosen_logps,
                ref_rejected_logps,
                chosen_rewards,
                rejected_rewards,
            )
        ]
        n = len(vals[0])
        if len(pair_idx) != n:
            raise RuntimeError(f"pair_dpo: batch has {n} losses but {len(pair_idx)} pair ids")
        records = self._pair_records[split]
        for i in range(n):
            c_rew, r_rew = vals[5][i], vals[6][i]
            row: dict[str, float | int | str] = {
                "prompt_id": lookup[pair_idx[i]],
                "step": step,
                "dpo_loss": vals[0][i],
                "policy_chosen_logp": vals[1][i],
                "policy_rejected_logp": vals[2][i],
                "ref_chosen_logp": vals[3][i],
                "ref_rejected_logp": vals[4][i],
                "chosen_reward": c_rew,
                "rejected_reward": r_rew,
                "margin": c_rew - r_rew,
                "chosen_tokens": chosen_tok[i] if i < len(chosen_tok) else 0,
                "rejected_tokens": rejected_tok[i] if i < len(rejected_tok) else 0,
            }
            records.append(row)
            self._last_batch_rows.append(row)


def build_dpo_config(
    output_dir: str,
    seed: int,
    *,
    epochs: int = config.DPO_EPOCHS,
    batch_size: int = config.DPO_BATCH_SIZE,
    grad_accum: int = config.DPO_GRAD_ACCUM,
    eval_steps: int = config.DPO_EVAL_STEPS,
    save_steps: int = config.DPO_SAVE_STEPS,
    logging_steps: int = config.DPO_LOGGING_STEPS,
    precompute_ref: bool = True,
    precompute_batch_size: int = config.DPO_PRECOMPUTE_REF_BATCH_SIZE,
    num_workers: int = config.DATALOADER_NUM_WORKERS,
    run_name: str | None = None,
    use_wandb: bool = True,
) -> DPOConfig:
    """Return a standardized DPOConfig shared across all Experiment 2 arms and 2-fold hardness scoring."""
    bf16 = common.use_bf16()
    return DPOConfig(
        output_dir=output_dir,
        num_train_epochs=epochs,
        beta=config.DPO_BETA,
        learning_rate=config.DPO_LR,
        lr_scheduler_type="cosine",
        warmup_ratio=config.DPO_WARMUP_RATIO,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=max(batch_size, precompute_batch_size if bf16 else batch_size),
        gradient_accumulation_steps=grad_accum,
        max_length=config.MAX_LENGTH,
        max_prompt_length=config.MAX_PROMPT_LENGTH,
        truncation_mode=config.TRUNCATION_MODE,
        dataset_num_proc=config.DATASET_NUM_PROC if bf16 else None,
        precompute_ref_log_probs=precompute_ref,
        precompute_ref_batch_size=precompute_batch_size,
        bf16=bf16,
        tf32=bf16,
        gradient_checkpointing=bf16,
        eval_strategy="steps" if eval_steps > 0 else "no",
        eval_steps=eval_steps if eval_steps > 0 else None,
        eval_on_start=eval_steps > 0,
        logging_steps=logging_steps,
        logging_first_step=True,
        save_strategy="steps" if save_steps > 0 else "no",
        save_steps=save_steps if save_steps > 0 else None,
        save_total_limit=config.SAVE_TOTAL_LIMIT,
        report_to=common.wandb_report_to(enabled=use_wandb),
        run_name=run_name,
        seed=seed,
        data_seed=seed,
        remove_unused_columns=False,
        dataloader_num_workers=num_workers if bf16 else 0,
        dataloader_pin_memory=bf16,
    )


def build_dpo_trainer(
    model: PreTrainedModel,
    ref_model: PreTrainedModel | None,
    tokenizer: PreTrainedTokenizerBase,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    args: DPOConfig,
    callbacks: list[object],
    *,
    cached_train_ref: tuple[list[float], list[float]] | None = None,
    cached_eval_ref: tuple[list[float], list[float]] | None = None,
) -> PairLoggingDPOTrainer:
    """Instantiate PairLoggingDPOTrainer with IndexedPreferenceCollator, prompt_id tracking, and optional ref cache."""
    collator = IndexedPreferenceCollator(pad_token_id=int(tokenizer.pad_token_id or 0))
    return PairLoggingDPOTrainer(
        model=model,
        ref_model=ref_model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=collator,
        callbacks=callbacks,
        train_prompt_ids=list(train_dataset["prompt_id"]),
        eval_prompt_ids=list(eval_dataset["prompt_id"]),
        cached_train_ref=cached_train_ref,
        cached_eval_ref=cached_eval_ref,
    )
