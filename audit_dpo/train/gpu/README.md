# Experiment 2 training bundle

Everything the GPU host runs, unpacked from `training_bundle.tar`: SFT, DPO, the 2-fold hardness check and the
benchmark generation that `eval/` judges. It needs no repository. `/etc/secrets/hf` is
needed by `publish_sft.py` and `publish_dpo.py`; `generate.py` reads it too, if present.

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
- `benchmarks.py`: loads AlpacaEval 2.0 (805), Arena-Hard-Auto v0.1 (500) and MT-Bench (80, two turns, from FastChat's
  question file) at pinned revisions, and cuts each reply at its stop token.
- `generate.py`: stripped replies for the SFT model and every DPO arm at Selective DPO's decoding (`config.py`:
  AlpacaEval sampled at 0.7 up to 2,048 tokens, Arena-Hard greedy up to 4,096, MT-Bench at FastChat's category
  temperatures up to 1,024), saved batch by batch so a stopped run resumes, stopping at `<|im_end|>` or
  `<|endoftext|>`, with no prompt cut, from fp32 weights under bf16 autocast (as validation ran); records each reply's
  tokens, why it ended (stop or its benchmark's cap), its prompt length and its special tokens. It uses the local run,
  else the published checkpoint pinned in `config.py` (`sft_model_revision`, `dpo_model_revisions`), and stops if an
  arm has neither. Arms named after the model split the work between GPUs, e.g. `python generate.py qwen3-1.7b sft
  full_dpo selective_dpo` on one and the other four arms on another.
- `smoke_test.py`: fast 16-pair end-to-end verification (CPU or GPU), including a resume from a checkpoint.
- `config.py`: pinned UltraChat-200k SFT dataset, seed (`42`), sequence lengths, hyperparameters, and one `ModelConfig`
  per model (`qwen3-0.6b` for the L4, `qwen3-1.7b` for an 80 GB GPU); every script takes the model as its argument,
  e.g. `python run_all.py qwen3-1.7b`.
- `run_all.py`: single entry point for one model's stages.
- `publish_sft.py`: uploads a finished SFT checkpoint to `auditdpo/<model>-sft` (write token in `/etc/secrets/hf`).
- `publish_dpo.py`: uploads each finished DPO arm checkpoint and run logs to `auditdpo/<model>-<arm>-seed<seed>` plus
  post-generation outputs, 2-fold hardness, and `checkpoints.json` (write token in `/etc/secrets/hf`).
- `run_and_stop_vast.sh`: on Vast.ai, sets up the venv and W&B and starts `run_all.py` in a detached tmux session;
  `AUTO_STOP=1` stops the instance at the end.
- `run_and_stop_gcp.sh`: on the GCP VM, runs `run_all.py` and then powers the VM off (`AUTO_STOP=1`).

</details>

The code here must not import anything from the repository.
