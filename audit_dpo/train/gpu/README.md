# GPU training

`MODEL` is `qwen3-0.6b`, `qwen3-1.7b`, `qwen3-0.6b-arena-hard`, `qwen3-1.7b-arena-hard` (Arena-Hard-Auto for a size's
published methods, below), `qwen3-8b-timing`, `qwen3-8b` or `qwen3-8b-replies` (Qwen3-8B on a B200, below); each one's
settings are in `config.py` (`MODELS`), and each published checkpoint's commit in `pins.json`, which the laptop's
pipeline writes after each run.

## Host

| Need | What |
|---|---|
| GPU | exactly one: the batch settings are for one, and the Hugging Face Trainer multiplies the batch by the GPU count. On a host with more, set `CUDA_VISIBLE_DEVICES=0`. |
| Python | 3.12 or newer: `numpy==2.5.5` and `scipy==1.18.1` need it. |
| Packages | `requirements.txt` pins the 11 top-level packages, not their dependencies; a new run's `manifest.json` lists every installed one (`installed`). |
| CUDA | `torch==2.8.0` from PyPI is the CUDA 12.8 build on Linux x86_64. NVIDIA's [CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html) list Linux driver ≥ 570.26 for it, or ≥ 525.60.13 under minor-version compatibility. |

The published runs: the GPU from each run's `manifest.json` (the model repo's `run/` at the revision pinned in
`pins.json`; the 2-fold check's in the SFT repo's `run/hardness_2fold/` at `main`), and the largest GPU memory logged
in `run/train_log.jsonl` (the 1.7B 2-fold check's in its two `train_log_<fold>.jsonl`; the 0.6B one published none):

| Run | GPU | Peak GPU memory (GiB, allocated / reserved) |
|---|---|---|
| 0.6B SFT | NVIDIA L4 | 11.7 / 13.7 |
| 0.6B DPO, six methods | NVIDIA A100-SXM4-80GB | 40.4 / 41.7 |
| 0.6B 2-fold check | NVIDIA A100-SXM4-80GB | |
| 1.7B SFT | NVIDIA H100 NVL | 27.9 / 37.7 |
| 1.7B DPO, six methods | NVIDIA H100 PCIe | 60.8 / 77.2 |
| 1.7B Confirmed DPO and Confirmed+Flipped DPO | NVIDIA H100 PCIe | 54.4 / 58.3 |
| 1.7B 2-fold check | NVIDIA H100 PCIe | 54.4 / 68.3 |
| 8B SFT | NVIDIA B200 | 80.5 / 81.7 |
| 8B Full, Selective and Audit DPO | NVIDIA B200 | 143.5 / 164.5 |

Every manifest records torch 2.8.0 and CUDA 12.8.

## Bundle

On the laptop, `make train-bundle` packs this folder and `dataset.json` (the pinned `auditdpo/train` revision) into
`runs/training_bundle.tar`. Copy it to the host once, for example `scp runs/training_bundle.tar <host>:` (Vast.ai:
`scp -P <port> ...`).

## Secrets

| File | Used for | Without it |
|---|---|---|
| `/etc/secrets/hf` | uploads to `config.HF_ORG` (`auditdpo`): each DPO method as it finishes, `publish_dpo.py`, `publish_sft.py`, checkpoint copies (`copy_checkpoints`) | `dpo.py` and `publish_dpo.py` log a warning and keep everything in `out/`; `publish_sft.py` stops |

The token needs write access to `HF_ORG`; to publish elsewhere, change `HF_ORG` in `config.py`.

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

`dpo.py` trains every method `dataset.json` gives the model; methods named after the model (`dpo.py $MODEL audit_dpo`)
are trained alone. With `/etc/secrets/hf`, a host that did not train the model's published methods runs only new ones,
named (see "New methods on a new host").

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
  from it. To retrain SFT, set `sft_model_repo` and `sft_model_revision` to `""` and the model's checkpoints in
  `pins.json` to `{}`, make `"sft"` the first of the model's `stages` (1.7B's lack it), and start from an empty
  `out/<model>/`: its reference log-probs and finished methods come from the old checkpoint.
- **Shared reference log-probs.** `dpo.py` trains Full DPO first and caches its reference log-probs in
  `out/<model>/ref_logps_fp32/seed42/`. The other methods and the 2-fold check read them instead of loading a reference
  model, matched by prompt id and answer hashes; Audit DPO's swapped pairs read them swapped. Full DPO computes them
  when there is no cache; any other method stops without one.

## New methods on a new host

On one GPU of the type the model's published DPO runs trained on (`dpo_gpu`: an H100 PCIe for `qwen3-1.7b`, an
A100-SXM4-80GB for `qwen3-0.6b`, a B200 for `qwen3-8b`; the 1.7B runs had 100 GB of disk):

```bash
AUTO_STOP=1 ./run_and_stop_vast.sh qwen3-1.7b confirmed_dpo confirmedflipped_dpo
```

or from the laptop, `make train-host HOST=root@<ip>:<port> CONFIG=qwen3-0.6b METHODS="confirmed_dpo
confirmedflipped_dpo"` (From the host to the laptop, step 2).

Before it, on the laptop: `make train-publish`, pin its commit in `audit_dpo.config.INPUTS`, `make data`, then
`make train-bundle`, which stops until the pinned training sets hold every set. Until that pin, `make reproduce` reports
the pinned training sets' `manifest.json` as different.

With methods named after the model, `run_all.py` runs `ARM_STAGES` for them:

1. `ref_cache.py` stops on another GPU type. It writes Full DPO's reference log-probs from its published per-pair
   losses (`run/pair_losses_{train,val}.parquet` at the pinned `full_dpo` revision) to
   `out/<model>/ref_logps_fp32/seed42/`, once that run's `manifest.json` shows it trained from this host's SFT
   checkpoint, then `source.json` naming both; it stops unless they cover every pair of each named method.
2. `dpo.py` trains only those methods and uploads each; each `manifest.json` names the cache's source in `ref_cache`.
3. `generate.py` answers the benchmarks with them; `gen_summary.json` names the uploaded checkpoint and the GPU.
4. `publish_dpo.py` uploads their replies, so the host can stop.

With `/etc/secrets/hf` on such a host, `ref_cache.py`, `dpo.py` and `publish_dpo.py` stop unless only new methods are
named: they would retrain a published method, or give the SFT repo a `checkpoints.json` listing this host's methods
only.

Then, on the laptop, step 2 of "From the host to the laptop" copies `out/` into `runs/` and pins the commit each
method's `gen_summary.json` names in `pins.json` (`published.json` names the later commit of the replies). Without the
host, put its `generations.jsonl` and `gen_summary.json` in `runs/<model>/<method>/seed42/`, from the method's repo's
`run/` at its "Upload <method> benchmark generations" commit; `make pipeline MODEL=<model>` pins them from there.

## Arena-Hard-Auto for the nine published models of a size

```bash
./run_and_stop_vast.sh qwen3-1.7b-arena-hard  # or qwen3-0.6b-arena-hard
```

With no method named, it runs SFT and the eight DPO methods in `dataset.json`; to split them across two hosts, name
each host's methods (`sft full_dpo selective_dpo audit_dpo rand50_dpo` on one, `len50_dpo easylen50_dpo confirmed_dpo
confirmedflipped_dpo` on the other). Every host has the same GPU type, with at least 48 GB: a batch holds 16 replies
of up to 4,096 tokens, and the batch size is a decoding setting, so it cannot shrink to fit a smaller GPU. Each model's
fp32 weights take about 7 GB of disk at 1.7B. `qwen3-1.7b-arena-hard` has `qwen3-1.7b`'s models and pins, and
`qwen3-0.6b-arena-hard` has `qwen3-0.6b`'s; they run only `generate.py`, so nothing uploads from the host: run them
without `AUTO_STOP`, copy the replies off, then stop the instance. They need no `/etc/secrets/hf`: the models and their
published replies (`auditdpo/eval` at the revision in `dataset.json`) are public. Per method, a run writes
`generations.jsonl` (the 885 published lines, unchanged, then 500 Arena-Hard rows) and `gen_summary_arena_hard.json`.
Copy those two files of each method into `runs/<model>/<method>/seed42/` on the laptop, or let `make train-host` copy
them (step 2 of "From the host to the laptop"). A rerun skips a method with `generations_done_arena_hard.json`.

## Qwen3-8B on a B200

```bash
./run_and_stop_vast.sh qwen3-8b-timing   # first: SFT's speed under each setting in config.SFT_TIMING_SETTINGS
./run_and_stop_vast.sh qwen3-8b          # SFT, publish_sft.py, ref_cache.py, then Full, Selective and Audit DPO
./run_and_stop_vast.sh qwen3-8b-replies  # then, on one GPU of more than 80 GB: the three benchmarks' replies
```

`qwen3-8b` needs one NVIDIA B200: DPO keeps fp32 weights, gradients and Adam states, about 131 GB. Give the host at
least 500 GB of disk, for two checkpoints of about 98 GB (DPO's; SFT's are about 49 GB), the SFT model and the base
model's download, and a fast upload. Its SFT runs micro-batches of 2 packs, 32 to a step, without gradient
checkpointing: the fastest of `timing.py`'s settings on the B200.

Every 30 minutes (`save_minutes`, in place of `save_steps`), a run saves a checkpoint on the host's disk, which a
stopped on-demand instance keeps, and resumes from its newest whole one. `qwen3-8b` uploads only its finished models.
With `copy_checkpoints`, for a spot host, each checkpoint is also copied to the public
`auditdpo/qwen3-8b-checkpoints` (`checkpoint_store.py`), beside the training: one folder per run (`sft/seed42`,
`<method>/seed42`), each copy replacing the last in one commit. The run's `stored.json` names the step copied. A
checkpoint saved while the copy before it runs stays on the host only. On a host without a whole checkpoint, a run
downloads its folder and resumes from it.

`publish_sft.py` writes `published.json`, from which the laptop pins the SFT checkpoint in `pins.json`, as `sft`.
`ref_cache.py` computes the reference log-probs from the SFT model, as Full DPO computes them without a cache, so a
resumed DPO run never computes them again. `qwen3-8b-replies` has `qwen3-8b`'s models and pins and runs only
`generate.py`, for AlpacaEval, MT-Bench and Arena-Hard-Auto; it uploads nothing and needs no `/etc/secrets/hf`. It
keeps each model's download (16.4 GB for SFT, 32.8 GB for each DPO model), so give its host at least 150 GB of disk.
The store keeps each run's last checkpoint: delete it once the four runs are published.

`qwen3-8b-timing` (`timing.py`) trains the real SFT code path for 12 steps under each setting in
`config.SFT_TIMING_SETTINGS`, each in its own process, so one out of memory does not stop the rest: one warm-up step,
`config.SFT_TIMING_STEPS` timed steps and one step traced by `torch.profiler`. It writes
`out/qwen3-8b/timing/<hostname>/<setting>.json`: seconds and tokens per step, the hours of the SFT run's 2,972 training steps at that speed (without its evaluations and saves),
6 × matmul params × tokens/s and its share of the GPU's dense BF16 peak, peak memory, the logged losses, and the
traced step's kernel time by kind, idle time and longest kernels. A setting that failed has only its exit code. It
uploads nothing and needs no token.

## Resume

Rerun the same command.

| Script | Finished, skipped on a rerun | A stopped run resumes from |
|---|---|---|
| `sft.py`, `dpo.py` | `done.json`, with `model/` or `published.json` | the newest whole `trainer_tmp/checkpoint-*` (at most 2 kept), else (`qwen3-8b`) the run's folder in `auditdpo/qwen3-8b-checkpoints`; the run's `train_log.jsonl` keeps the lines logged before it |
| `two_fold_hardness.py` | `done.json` | each scored fold's `pair_losses_<fold>.parquet`, then `tmp_<fold>/checkpoint-*` |
| `generate.py` | `generations_done.json` (`generations_done_arena_hard.json` for `-arena-hard`) | `replies.partial.jsonl`, batch by batch |
| SFT and DPO uploads | `published.json` | |

To redo a run, delete its folder; to redo only its replies, delete `generations_done.json` and
`replies.partial.jsonl`.

## Outputs

```text
out/
  run.log                    run_and_stop_vast.sh's log (run_and_stop_gcp.sh: run_all.log)
  _smoke/                    smoke_test.py
  <model>/
    checkpoints.json         each published run's repo and commit
    ref_logps_fp32/seed42/   Full DPO's reference log-probs: train.parquet, val.parquet (ref_cache.py: source.json)
    sft/seed42/              model/, train_log.jsonl, val_metrics.json, manifest.json, done.json, replies
                             (qwen3-8b: published.json, stored.json)
    <method>/seed42/         model/, train_log.jsonl, pair_losses_train.parquet, pair_losses_val.parquet,
                             val_metrics.json, manifest.json, done.json, published.json, replies
    hardness_2fold/seed42/   pair_losses_heldout.parquet, pair_losses_<fold>.parquet, train_log_<fold>.jsonl,
                             manifest.json, done.json
```

The replies are `generations.jsonl`, `gen_summary.json`, `generations_done.json` and `replies.partial.jsonl`;
an `-arena-hard` configuration writes `gen_summary_arena_hard.json` and `generations_done_arena_hard.json` in place of
the second and the third.

## From the host to the laptop

1. The uploads put each model and its `run/` logs on Hugging Face as `auditdpo/<model>-<name>` (`MODEL_NAMES`, such
   as `auditdpo/qwen3-1.7b-full-dpo`); `publish_dpo.py` also gives the SFT repo the SFT replies, the 2-fold losses and
   `checkpoints.json`.
2. Copy `out/<model>/` from the host into the laptop's `runs/<model>/` (`model/` is not needed) with `make train-host
   HOST=root@<ip>:<port> CONFIG=<config>` on the laptop (`METHODS="confirmed_dpo confirmedflipped_dpo"`: only those
   new methods):
   - first copy `/etc/secrets/hf`, of Secrets above, to the host for a configuration that uploads;
   - it sends the bundle and starts the run, unless one is running there (it stops if that one runs another
     configuration), and shows setup's warnings, such as a missing key; a configuration that trains stops first if
     the host has no `/etc/secrets/hf` to publish its checkpoints with;
   - for `qwen3-8b` and `qwen3-8b-replies`, it first gives a host without `out/<model>/` the newest backup of that
     configuration, a lost host's, so its runs go on;
   - it backs up `out/` to `runs/gpu_backup/<config>_<host>.tar` every 5 minutes, each file under 100 MB but those
     in `trainer_tmp/` and `model/`, and logs each run's step in `stored.json` when it changes; `make train-dashboard`
     adds the new training logs in it to the MLflow dashboards, as `make pipeline HOST=...` does after each copy;
   - when the run exits with code 0, it copies the same files, but `replies.partial.jsonl`, into `runs/`; it stops,
     copying nothing, if a host file would change a local file rather than add lines to it;
   - it pins in `pins.json` the checkpoint each new DPO run's `gen_summary.json` names, or, for a run without replies
     (`qwen3-8b`'s, its SFT run's too), its `published.json`, and stops if one differs from its pin;
   - then stop or destroy the instance: `make train-host` leaves it running.

   `make pipeline MODEL=<model> PAY=True HOST=... CONFIG=...` does the same, checks each copied reply file holds all
   its items, then judges (paid), scores and draws the figures. The eval and analysis steps read `generations.jsonl`,
   `gen_summary.json`, `full_dpo/seed42/pair_losses_train.parquet` and `hardness_2fold/seed42/pair_losses_heldout.parquet`
   there.
3. `make eval-judge` (paid), then `make eval-publish`, which publishes the replies, judge calls and losses to
   `auditdpo/eval`, downloads the new revision, checks it holds each file as uploaded and pins it in `pins.json`.
   `make pipeline MODEL=<model> PUBLISH=True` does it once each of the model's runs has its replies and no call is owed.
