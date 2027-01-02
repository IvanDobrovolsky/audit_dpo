"""Train the shared SFT reference checkpoint from the model's Qwen3 base on pinned UltraChat-200k using TRL SFTTrainer.

Uses Hugging Face TRL's ``SFTTrainer`` (Apache-2.0) and Qwen3's ChatML format (Apache-2.0), adding explicit
``{% generation %}`` assistant-mask delimiters with thinking disabled so loss is computed only on assistant tokens.
"""

import gc
import logging
import time
from pathlib import Path

import checkpoint_store
import common
import config
import pair_metrics
import torch
from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizerBase
from trl import SFTConfig, SFTTrainer

logger = logging.getLogger(__name__)


class HealthSFTTrainer(SFTTrainer):
    """SFTTrainer that injects perplexity, calibration, generalization gaps, throughput, and VRAM into every log."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._health = common.health_tracker(
            mode="sft", base_lr=float(self.args.learning_rate), max_grad_norm=float(self.args.max_grad_norm or 1.0)
        )

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """Merge TRL SFT metrics, enrich with health diagnostics, and forward to Trainer.log."""
        mode = "train" if self.model.training else "eval"
        metrics = {k: sum(v) / len(v) for k, v in self._metrics[mode].items()}
        if mode == "eval":
            metrics = {f"eval_{k}": v for k, v in metrics.items()}
        logs.update(metrics)
        self._metrics[mode].clear()
        self._health.enrich(logs, int(getattr(self.state, "global_step", 0)))
        super(SFTTrainer, self).log(logs, start_time)


# Minimal ChatML template with TRL's {% generation %} assistant mask markers and zero <think> tags.
CHATML_ASSISTANT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'assistant' -%}"
    "{{- '<|im_start|>assistant\\n' -}}"
    "{%- generation -%}"
    "{{- message['content'] + '<|im_end|>\\n' -}}"
    "{%- endgeneration -%}"
    "{%- else -%}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n' -}}"
    "{%- endif -%}"
)


def ensure_assistant_mask_template(tokenizer: PreTrainedTokenizerBase) -> None:
    """Ensure the tokenizer's chat template supports TRL assistant_only_loss without injecting <think> blocks."""
    probe = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    try:
        out = tokenizer.apply_chat_template(probe, tokenize=True, return_assistant_tokens_mask=True, return_dict=True)
        rendered = tokenizer.apply_chat_template(probe, tokenize=False)
        if sum(out.get("assistant_masks", [])) > 0 and "<think>" not in rendered:
            return
    except (TypeError, ValueError):
        pass
    tokenizer.chat_template = CHATML_ASSISTANT_TEMPLATE
    out = tokenizer.apply_chat_template(probe, tokenize=True, return_assistant_tokens_mask=True, return_dict=True)
    if sum(out.get("assistant_masks", [])) == 0:
        raise RuntimeError("sft: chat template produced empty assistant mask")
    logger.info("set ChatML assistant-mask chat template (no <think> blocks)")


def load_sft_splits(seed: int) -> tuple[Dataset, Dataset]:
    """Load pinned UltraChat-200k train_sft and test_sft splits, optionally subsampling deterministically."""
    train_ds = load_dataset(config.SFT_DATASET, revision=config.SFT_DATASET_REVISION, split=config.SFT_TRAIN_SPLIT)
    eval_ds = load_dataset(config.SFT_DATASET, revision=config.SFT_DATASET_REVISION, split=config.SFT_EVAL_SPLIT)
    if config.SFT_MAX_SAMPLES is not None and len(train_ds) > config.SFT_MAX_SAMPLES:
        train_ds = train_ds.shuffle(seed=seed).select(range(config.SFT_MAX_SAMPLES))
    if len(eval_ds) > config.SFT_EVAL_MAX_SAMPLES:
        eval_ds = eval_ds.shuffle(seed=seed).select(range(config.SFT_EVAL_MAX_SAMPLES))
    keep = {"messages"}
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in keep])
    eval_ds = eval_ds.remove_columns([c for c in eval_ds.column_names if c not in keep])
    return train_ds, eval_ds


def sft_args(
    seed: int,
    folder: Path,
    *,
    batch_size: int,
    grad_accum: int,
    eval_steps: int,
    save_steps: int,
    logging_steps: int,
    packing: bool,
    max_steps: int = -1,
    gradient_checkpointing: bool = config.SFT_GRADIENT_CHECKPOINTING,
) -> SFTConfig:
    """Return the SFT run's TRL settings; timing.py changes only its steps, micro-batch and checkpointing."""
    bf16 = common.use_bf16()
    return SFTConfig(
        output_dir=str(folder / "trainer_tmp"),
        num_train_epochs=config.SFT_EPOCHS,
        max_steps=max_steps,
        learning_rate=config.SFT_LR,
        lr_scheduler_type="cosine",
        warmup_ratio=config.SFT_WARMUP_RATIO,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        max_length=config.MAX_LENGTH,
        packing=packing,
        assistant_only_loss=True,
        dataset_num_proc=config.DATASET_NUM_PROC if bf16 else None,
        bf16=bf16,
        tf32=bf16,
        gradient_checkpointing=bf16 and gradient_checkpointing,
        eval_strategy="steps" if eval_steps > 0 else "no",
        eval_steps=eval_steps if eval_steps > 0 else None,
        eval_on_start=eval_steps > 0,
        logging_steps=logging_steps,
        logging_first_step=True,
        save_strategy="steps" if save_steps > 0 else "no",
        save_steps=save_steps if save_steps > 0 else None,
        save_total_limit=config.SAVE_TOTAL_LIMIT,
        report_to=[],
        run_name=f"{config.MODEL_SLUG}-sft-seed{seed}",
        seed=seed,
        data_seed=seed,
        dataloader_num_workers=config.DATALOADER_NUM_WORKERS if bf16 else 0,
        dataloader_pin_memory=bf16,
    )


def run_sft(
    seed: int,
    train_ds: Dataset,
    eval_ds: Dataset,
    out_dir: Path | None = None,
    *,
    batch_size: int = config.SFT_BATCH_SIZE,
    grad_accum: int = config.SFT_GRAD_ACCUM,
    eval_steps: int = config.SFT_EVAL_STEPS,
    save_steps: int = config.SFT_SAVE_STEPS,
    logging_steps: int = config.SFT_LOGGING_STEPS,
    packing: bool = config.SFT_PACKING,
) -> Path:
    """Run 1-epoch SFT on the model's Qwen3 base and save weights, logs, val_metrics.json, manifest.json and done.json."""
    folder = common.run_dir("sft", seed, out_dir)
    if common.trained(folder):
        logger.info("sft seed%s: already done at %s; skipping", seed, folder)
        return folder
    callbacks = checkpoint_store.callbacks(folder)  # fetches the last copied checkpoint first
    t0 = time.monotonic()
    common.set_deterministic(seed)
    tokenizer = common.load_tokenizer(config.BASE_MODEL, config.BASE_MODEL_REVISION)
    ensure_assistant_mask_template(tokenizer)
    model = common.load_model(config.BASE_MODEL, config.BASE_MODEL_REVISION)
    args = sft_args(
        seed,
        folder,
        batch_size=batch_size,
        grad_accum=grad_accum,
        eval_steps=eval_steps,
        save_steps=save_steps,
        logging_steps=logging_steps,
        packing=packing,
    )
    trainer = HealthSFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    logger.info("sft seed%s: training on %s examples (eval %s)", seed, len(train_ds), len(eval_ds))
    resume = common.resume_point(folder)
    train_out = trainer.train(resume_from_checkpoint=resume)
    eval_metrics = trainer.evaluate()
    common.save_weights_only(trainer.model, tokenizer, folder)
    common.cleanup_checkpoints(folder / "trainer_tmp")
    elapsed_s = round(time.monotonic() - t0, 1)
    val_payload = {k: float(v) for k, v in eval_metrics.items()}
    if "eval_loss" in val_payload:
        val_payload["eval_perplexity"] = round(pair_metrics.safe_exp(val_payload["eval_loss"]), 6)
    val_payload["final_train_loss"] = round(float(train_out.training_loss), 6)
    val_payload["final_train_perplexity"] = round(pair_metrics.safe_exp(float(train_out.training_loss)), 6)
    common.write_json(folder / "val_metrics.json", val_payload)
    common.write_json(
        folder / "manifest.json",
        common.runtime_metadata(
            seed,
            {
                "stage": "sft",
                "base_model": config.BASE_MODEL,
                "base_model_revision": config.BASE_MODEL_REVISION,
                "sft_dataset": config.SFT_DATASET,
                "sft_dataset_revision": config.SFT_DATASET_REVISION,
                "n_train": len(train_ds),
                "n_eval": len(eval_ds),
                "max_length": config.MAX_LENGTH,
                "packing": packing,
                "lr": config.SFT_LR,
                "effective_batch_size": batch_size * grad_accum,
                "micro_batch_size": batch_size,
                "gradient_checkpointing": args.gradient_checkpointing,
                "train_loss": round(float(train_out.training_loss), 6),
                "elapsed_s": elapsed_s,
            },
        ),
    )
    common.mark_done(folder, {"stage": "sft", "elapsed_s": elapsed_s, "eval_loss": eval_metrics.get("eval_loss")})
    logger.info("sft seed%s: finished in %.1fs; weights saved to %s", seed, elapsed_s, folder / "model")
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return folder


def main() -> None:
    """Train the SFT checkpoint for every seed in config.SEEDS."""
    for seed in config.SEEDS:
        train_ds, eval_ds = load_sft_splits(seed)
        run_sft(seed, train_ds, eval_ds)


if __name__ == "__main__":
    common.setup_logging()
    main()
