# Experiment 2 training bundle

Everything the GPU host needs, unpacked from `training_bundle.tar`. It needs no repository; only `publish_sft.py` needs a key.

<details open>
<summary>Files</summary>

- `dataset.json`: the Hugging Face repo (`auditdpo/dpo-training-sets`), its pinned revision, and the six method names
  (`full_dpo`, `selective_dpo`, `audit_dpo`, `rand50_dpo`, `len50_dpo`, `easylen50_dpo`). Each has a `train` split and
  the shared `validation` split in TRL's conversational preference format.
- `requirements.txt`: pinned PyTorch/TRL/Transformers packages, installed with `pip` into `.venv`.
- `common.py`: logging, determinism, tokenizer (`enable_thinking=False`), `JsonlLogCallback`, manifests, and `done.json`.
- `pair_metrics.py`: pure-pandas per-pair DPO loss and KL-by-length summaries.
- `pair_dpo.py`: `PairLoggingDPOTrainer` (`DPOTrainer` subclass) and `IndexedPreferenceCollator` to record exact
  per-pair DPO log-loss, log-probs, rewards, and completion token lengths.
- `sft.py`: 1-epoch SFT of the chosen base model using `SFTTrainer` (`packing=True`, `assistant_only_loss=True`).
- `dpo.py`: 1-epoch DPO across all six methods from the shared SFT checkpoint (fp32 weights, bf16 compute), saving
  `pair_losses_train.parquet`, `pair_losses_val.parquet`, `val_metrics.json`, `train_log.jsonl`, and weights-only
  `model/`; each checkpoint keeps the train rows so far, and a run stops unless every pair has exactly one row.
- `two_fold_hardness.py`: Selective DPO's 2-fold held-out DPO scoring on the SFT checkpoint
  (`pair_losses_heldout.parquet`).
- `smoke_test.py`: fast 16-pair end-to-end verification (CPU or GPU), including a resume from a checkpoint.
- `config.py`: pinned UltraChat-200k SFT dataset, seed (`42`), sequence lengths, hyperparameters, and one `ModelConfig`
  per model (`qwen3-0.6b` for the L4, `qwen3-1.7b` for an 80 GB GPU); every script takes the model as its argument,
  e.g. `python run_all.py qwen3-1.7b`.
- `run_all.py`: single entry point for one model's stages.
- `publish_sft.py`: uploads a finished SFT checkpoint to `auditdpo/<model>-sft` (write token in `/etc/secrets/hf`).
- `run_and_stop_vast.sh`: on Vast.ai, sets up the venv and W&B and starts `run_all.py` in a detached tmux session;
  `AUTO_STOP=1` stops the instance at the end.
- `run_and_stop_gcp.sh`: on the GCP VM, runs `run_all.py` and then powers the VM off (`AUTO_STOP=1`).

</details>

The code here must not import anything from the repository.
