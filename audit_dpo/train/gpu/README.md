# GPU training

`MODEL` is `qwen3-0.6b` or `qwen3-1.7b`; each one's settings are in `config.py` (`MODELS`).

## Host

| Need | What |
|---|---|
| GPU | exactly one: the batch settings are for one, and the Hugging Face Trainer multiplies the batch by the GPU count. On a host with more, set `CUDA_VISIBLE_DEVICES=0`. |
| Python | 3.12 or newer: `numpy==2.5.5` and `scipy==1.18.1` need it. |
| Packages | `requirements.txt` pins the 12 top-level packages, not their dependencies. |
| CUDA | `torch==2.8.0` from PyPI is the CUDA 12.8 build on Linux x86_64. NVIDIA's [CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html) list Linux driver ≥ 570.26 for it, or ≥ 525.60.13 under minor-version compatibility. |

The published runs: the GPU from each run's `manifest.json` (the model repo's `run/` at the revision pinned in
`config.py`; the 2-fold check's in the SFT repo's `run/hardness_2fold/` at `main`), and the largest GPU memory logged
in `run/train_log.jsonl` (the 1.7B 2-fold check's in its two `train_log_<fold>.jsonl`; the 0.6B one published none):

| Run | GPU | Peak GPU memory (GiB, allocated / reserved) |
|---|---|---|
| 0.6B SFT | NVIDIA L4 | 11.7 / 13.7 |
| 0.6B DPO, six methods | NVIDIA A100-SXM4-80GB | 40.4 / 41.7 |
| 0.6B 2-fold check | NVIDIA A100-SXM4-80GB | |
| 1.7B SFT | NVIDIA H100 NVL | 27.9 / 37.7 |
| 1.7B DPO, six methods | NVIDIA H100 PCIe | 60.8 / 77.2 |
| 1.7B 2-fold check | NVIDIA H100 PCIe | 54.4 / 68.3 |

Every manifest records torch 2.8.0 and CUDA 12.8.

## Bundle

On the laptop, `make train-bundle` packs this folder and `dataset.json` (the pinned `auditdpo/train` revision) into
`runs/training_bundle.tar`. Copy it to the host once, for example `scp runs/training_bundle.tar <host>:` (Vast.ai:
`scp -P <port> ...`).

## Secrets

| File | Used for | Without it |
|---|---|---|
| `/etc/secrets/hf` | uploads to `config.HF_ORG` (`auditdpo`): each DPO method as it finishes, `publish_dpo.py`, `publish_sft.py` | `dpo.py` and `publish_dpo.py` log a warning and keep everything in `out/`; `publish_sft.py` stops |
| `/etc/secrets/forge` (optional) | W&B: `run_and_stop_vast.sh` adds it to `~/.netrc` | no W&B; the training logs stay in `out/` |

The token needs write access to `HF_ORG`; to publish elsewhere, change `HF_ORG` in `config.py`.

## Turning off W&B and uploads

- W&B: set `WANDB_MODE=disabled`, or `WANDB_ENABLED = False` in `config.py`. Without W&B credentials nothing is sent.
- Your own W&B: `WANDB_ENTITY` and `WANDB_PROJECT` from the environment win over `config.WANDB_ENTITY` (the team's) and
  `config.WANDB_PROJECT`.
- Uploads: leave out `/etc/secrets/hf`.

## Setup

```bash
MODEL=qwen3-1.7b
tar -xf training_bundle.tar
cd training_bundle
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python smoke_test.py $MODEL
```

## SFT

```bash
.venv/bin/python sft.py $MODEL
.venv/bin/python publish_sft.py $MODEL
```

## DPO

```bash
.venv/bin/python dpo.py $MODEL
.venv/bin/python two_fold_hardness.py $MODEL
```

## Generation

```bash
.venv/bin/python generate.py $MODEL
```

## All stages

```bash
.venv/bin/python run_all.py $MODEL
```

On Vast.ai:

```bash
./run_and_stop_vast.sh $MODEL
```

On GCP:

```bash
./run_and_stop_gcp.sh $MODEL
```

`run_all.py` runs the model's `stages`: `qwen3-0.6b` sft, dpo, two_fold_hardness, generate, publish_dpo; `qwen3-1.7b`
dpo, two_fold_hardness, generate.

- **SFT is skipped** while the model's `sft_model_repo` is set; both pin the published SFT checkpoint, and DPO starts
  from it. To retrain SFT, set `sft_model_repo` and `sft_model_revision` to `""`, make `"sft"` the first of the model's
  `stages` (1.7B's lack it), and start from an empty `out/<model>/`: its reference log-probs and finished methods come
  from the old checkpoint.
- **Shared reference log-probs.** `dpo.py` trains Full DPO first and caches its reference log-probs in
  `out/<model>/ref_logps_fp32/seed42/`. The other methods and the 2-fold check read them instead of loading a reference
  model, matched by prompt id and answer hashes; Audit DPO's swapped pairs read them swapped. A method that finds no
  matching cache computes its own.

## Resume

Rerun the same command.

| Script | Finished, skipped on a rerun | A stopped run resumes from |
|---|---|---|
| `sft.py`, `dpo.py` | `done.json` | the newest `trainer_tmp/checkpoint-*` (at most 2 kept) |
| `two_fold_hardness.py` | `done.json` | each scored fold's `pair_losses_<fold>.parquet`, then `tmp_<fold>/checkpoint-*` |
| `generate.py` | `generations_done.json` | `replies.partial.jsonl`, batch by batch |
| DPO uploads | `published.json` | |

To redo a run, delete its folder; to redo only its replies, delete `generations_done.json` and
`replies.partial.jsonl`.

## Outputs

```text
out/
  run.log                    run_and_stop_vast.sh's log (run_and_stop_gcp.sh: run_all.log)
  _smoke/                    smoke_test.py
  <model>/
    checkpoints.json         each published run's repo and commit
    ref_logps_fp32/seed42/   Full DPO's reference log-probs: train.parquet, val.parquet
    sft/seed42/              model/, train_log.jsonl, val_metrics.json, manifest.json, done.json, replies
    <method>/seed42/         model/, train_log.jsonl, pair_losses_train.parquet, pair_losses_val.parquet,
                             val_metrics.json, manifest.json, done.json, published.json, replies
    hardness_2fold/seed42/   pair_losses_heldout.parquet, pair_losses_<fold>.parquet, train_log_<fold>.jsonl,
                             manifest.json, done.json
```

The replies are `generations.jsonl`, `gen_summary.json`, `generations_done.json` and `replies.partial.jsonl`.

## From the host to the laptop

1. The uploads put each model and its `run/` logs on Hugging Face as `auditdpo/<model>-<name>` (`MODEL_NAMES`, such
   as `auditdpo/qwen3-1.7b-full-dpo`); `publish_dpo.py` also gives the SFT repo the SFT replies, the 2-fold losses and
   `checkpoints.json`.
2. Copy `out/<model>/` from the host into the laptop's `runs/<model>/` (`model/` is not needed). The eval and analysis
   steps read `generations.jsonl`, `gen_summary.json`, `full_dpo/seed42/pair_losses_train.parquet` and
   `hardness_2fold/seed42/pair_losses_heldout.parquet` there.
3. `make eval-judge` (paid), then `make eval-publish`, which publishes the replies, judge calls and losses to
   `auditdpo/eval`.
   Pin its commit in `audit_dpo.config.REVISIONS`; `make data` downloads it for `make reproduce`.
