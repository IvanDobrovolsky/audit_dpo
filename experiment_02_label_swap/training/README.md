# Experiment 2 training bundle

Everything the GPU host needs, unpacked from `training_bundle.tar`. It needs no repository and no API key.

<details open>
<summary>Files</summary>

- `dataset.json`: the Hugging Face repo (`auditdpo/dpo-training-sets`), its pinned revision, and the six method names
  (`full_dpo`, `selective_dpo`, `audit_dpo`, `rand50_dpo`, `len50_dpo`, `easylen50_dpo`). Each has a `train` split and
  the shared `validation` split in TRL's conversational preference format.
- `requirements.txt`: pinned PyTorch/TRL/Transformers packages, installed with `pip` into `.venv`.
- `config.py`: pinned base model (`Qwen/Qwen3-0.6B-Base`), pinned UltraChat-200k SFT dataset, seed (`42`), sequence
  lengths, and hyperparameters.
- `common.py`: logging, determinism, tokenizer (`enable_thinking=False`), `JsonlLogCallback`, manifests, and `done.json`.
- `pair_metrics.py`: pure-pandas per-pair DPO loss and KL-by-length summaries.
- `pair_dpo.py`: `PairLoggingDPOTrainer` (`DPOTrainer` subclass) and `IndexedPreferenceCollator` to record exact
  per-pair DPO log-loss, log-probs, rewards, and completion token lengths.
- `sft.py`: 1-epoch SFT on `Qwen/Qwen3-0.6B-Base` using `SFTTrainer` (`packing=True`, `assistant_only_loss=True`).
- `dpo.py`: 1-epoch DPO across all six methods from the shared SFT checkpoint, saving `pair_losses_train.parquet`,
  `pair_losses_val.parquet`, `val_metrics.json`, `train_log.jsonl`, and weights-only `model/`.
- `two_fold_hardness.py`: Selective DPO's 2-fold held-out DPO scoring on `Qwen3-0.6B-SFT` (`pair_losses_heldout.parquet`).
- `smoke_test.py`: fast 16-pair end-to-end verification (CPU or GPU).
- `run_all.py` and `run_and_stop.sh`: single `tmux` entry point (`AUTO_STOP=1` powers off the VM on completion).

</details>

The code here must not import anything from the repository.
