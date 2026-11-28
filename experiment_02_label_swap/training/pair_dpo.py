"""TRL DPOTrainer subclass and collator that record exact per-pair DPO log-loss, log-probs, and token lengths.

Builds on Hugging Face TRL's ``DPOTrainer`` and ``DataCollatorForPreference`` (Apache-2.0,
https://github.com/huggingface/trl). Modifications: (1) preserve integer ``pair_idx`` through collation so every
example maps back to its UltraFeedback ``prompt_id``; (2) intercept ``get_batch_loss_metrics`` and ``dpo_loss`` to
record per-pair losses, policy/reference log-probs, rewards, and completion token lengths without altering TRL's math.
"""

import logging

import common
import config
import pair_metrics
import pandas as pd
import torch
from datasets import Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from trl import DPOConfig, DPOTrainer
from trl.trainer.dpo_trainer import DataCollatorForPreference

logger = logging.getLogger(__name__)

RAW_TEXT_COLUMNS = ("prompt_id", "prompt", "chosen", "rejected")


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


class PairLoggingDPOTrainer(DPOTrainer):
    """DPOTrainer that captures per-pair DPO loss, log-probs, rewards and completion lengths without altering math."""

    def __init__(
        self,
        *args: object,
        train_prompt_ids: list[str] | None = None,
        eval_prompt_ids: list[str] | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.train_dataset, self._train_lookup = _attach_pair_indices(self.train_dataset, train_prompt_ids)
        self.eval_dataset, self._eval_lookup = _attach_pair_indices(self.eval_dataset, eval_prompt_ids)
        self._batch_ctx: tuple[str, list[int], list[int], list[int]] | None = None
        self._pair_records: dict[str, list[dict[str, float | int | str]]] = {"train": [], "eval": []}

    def reset_pair_records(self, split: str) -> None:
        """Clear accumulated per-pair records for ``split`` (useful before a dedicated final eval pass)."""
        self._pair_records[split] = []

    def pair_table(self, split: str) -> pd.DataFrame:
        """Return all recorded per-pair stats for ``split`` as a normalized DataFrame."""
        return pair_metrics.pair_dataframe(self._pair_records[split])

    def get_batch_loss_metrics(
        self, model: PreTrainedModel, batch: dict[str, torch.Tensor], train_eval: str = "train"
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Stash batch pair_idx and completion lengths before delegating to TRL's DPO forward and loss."""
        pair_idx = batch["pair_idx"].detach().cpu().tolist() if "pair_idx" in batch else []
        pad_id = int(getattr(self.processing_class, "pad_token_id", 0) or 0)
        chosen_tok = _completion_lengths(batch, "chosen", pad_id)
        rejected_tok = _completion_lengths(batch, "rejected", pad_id)
        clean_batch = {k: v for k, v in batch.items() if k != "pair_idx"}
        self._batch_ctx = (train_eval, pair_idx, chosen_tok, rejected_tok)
        try:
            return super().get_batch_loss_metrics(model, clean_batch, train_eval=train_eval)
        finally:
            self._batch_ctx = None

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
            return
        records = self._pair_records[split]
        for i in range(n):
            c_rew, r_rew = vals[5][i], vals[6][i]
            records.append(
                {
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
            )


def build_dpo_config(
    output_dir: str,
    seed: int,
    *,
    epochs: int = config.DPO_EPOCHS,
    batch_size: int = config.DPO_BATCH_SIZE,
    grad_accum: int = config.DPO_GRAD_ACCUM,
    eval_steps: int = config.DPO_EVAL_STEPS,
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
        precompute_ref_log_probs=precompute_ref,
        precompute_ref_batch_size=precompute_batch_size,
        bf16=bf16,
        tf32=bf16,
        gradient_checkpointing=bf16,
        eval_strategy="steps" if eval_steps > 0 else "no",
        eval_steps=eval_steps if eval_steps > 0 else None,
        logging_steps=logging_steps,
        save_strategy="no",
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
    ref_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    args: DPOConfig,
    callbacks: list[object],
) -> PairLoggingDPOTrainer:
    """Instantiate PairLoggingDPOTrainer with IndexedPreferenceCollator and prompt_id tracking."""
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
    )
