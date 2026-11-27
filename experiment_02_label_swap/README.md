# Experiment 2: label-swap training

**Question (Q2).** Does fixing the mislabeled pairs give a better model than dropping them (Selective DPO) or
keeping them (DPO)?

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 30, "rankSpacing": 28}}}%%
flowchart TD
    data[("ultrafeedback_binarized (train_prefs, test_prefs): dpo, val<br/>auditdpo/panel (pairs.parquet): audit_dpo<br/>auditdpo/length-subsets: selective_dpo, rand50, len50, easylen50")] --> bundle["bundle.py (laptop)<br/>One training file per method and the validation file"]
    bundle --> setup["setup.sh + verify.py (GPU, no keys)<br/>scp and unpack, install venv, pull SFT checkpoints"]
    setup --> train["train.sh --model MODEL (GPU, paid)<br/>train.py (each method × seed) and generate.py"]
    train --> eval["eval.py (laptop, paid)<br/>rsync outputs back; score AlpacaEval, Arena-Hard, MT-Bench"]
    eval --> results[("results/<br/>training.json, benchmarks.csv")]

    classDef step fill:#F4F1EB,stroke:#8C1515,color:#2E2D29
    class data,bundle,setup,train,eval,results step
    linkStyle default stroke:#B1040E
```

## Flow

1. **Laptop — build the training files:** `bundle.py` reads the pinned inputs and writes one file per method, the
   validation file and `manifest.json` to `runs/exp2/data/`.
2. **Laptop → GPU — ship and set up (no secrets on GPU):** `scp` the tar, unpack it, and run `setup.sh` to create
   `.venv`, install pinned packages, download the pinned SFT checkpoints, and run `verify.py` (checksums, GPU/bf16,
   short smoke test).
3. **GPU — train and generate:** `train.sh --model <name>` runs the trainer as a fixed black box over every
   `(method, seed)` in `config.py`, skipping finished runs, then `generate.py` produces benchmark completions.
4. **GPU → Laptop — pull and score:** `rsync` logs, metrics and generations back; `eval.py` scores them locally into
   `results/`.

## Run

Build the training files on your machine:

```bash
make experiment2:bundle
```

Copy to the GPU host, unpack and verify:

```bash
scp runs/training_bundle.tar gpu:~/
ssh gpu 'mkdir -p ~/training_bundle && tar -xf ~/training_bundle.tar -C ~/training_bundle'
cd ~/training_bundle && ./setup.sh
```

Train and generate on the GPU host (inside `tmux`):

```bash
./train.sh --model qwen3-0.6b
./train.sh --model qwen3-1.7b
```

Pull outputs back to your machine and score:

```bash
rsync -avz --exclude='*.safetensors' gpu:~/training_bundle/out/ runs/exp2/
make experiment2:eval
```

## Methods

Every method shares the same trainer, hyperparameters, seeds and evaluation; only the training data changes. Each
method's file, `runs/exp2/data/<method>.parquet`, has `prompt_id`, `prompt`, `chosen` and `rejected`, sorted by
`prompt_id`.

| Method | Pairs | Labels | Comes from |
|---|---|---|---|
| `dpo` | 60,679 | UltraFeedback | `audit_dpo.ultrafeedback.load_ranked_pairs()` |
| `selective_dpo` | 30,340 | UltraFeedback | `in_easy50` in [auditdpo/length-subsets](https://huggingface.co/datasets/auditdpo/length-subsets) |
| `audit_dpo` | 60,679 | swapped where `flip` = 1 | `flip` in `pairs.parquet` on [auditdpo/panel](https://huggingface.co/datasets/auditdpo/panel) |
| `rand50` | 30,340 | UltraFeedback | `in_rand50` |
| `len50` | 30,340 | UltraFeedback | `in_len50` |
| `easylen50` | 30,340 | UltraFeedback | `in_easylen50` |

Validation split for loss and KL curves: pinned `test_prefs` from `HuggingFaceH4/ultrafeedback_binarized`, 2,000
pairs in `validation.parquet`, none of whose prompts is in training.

70 of the 60,679 training pairs have an empty answer in UltraFeedback itself (9 chosen, 61 rejected); they are kept.

## Bundle layout

`training_bundle.tar` is self-contained (zero imports from `audit_dpo/`, zero API or HF keys):

```text
training_bundle/
├── setup.sh            # create .venv, install requirements.txt, pull pinned SFT models, run verify.py
├── train.sh            # run train.py and generate.py for --model <name> over all methods × seeds
├── requirements.txt    # exported from uv.lock (--only-group train)
├── manifest.json       # rows per file, the pairs Audit DPO swaps, the pinned inputs
├── config.py           # pinned SFT checkpoints, methods, seeds, shared hyperparameters
├── verify.py           # check the manifest's row counts, CUDA/bf16/VRAM and a short smoke step
├── train.py            # black box: (data, model, method, seed) -> out/<model>/<method>/seed<k>/
├── generate.py         # benchmark generations (AlpacaEval 2.0, Arena-Hard-Auto, MT-Bench)
└── data/               # written by bundle.py
    ├── dpo.parquet, selective_dpo.parquet, audit_dpo.parquet, rand50.parquet, len50.parquet, easylen50.parquet
    └── validation.parquet
```

Each finished run writes `out/<model>/<method>/seed<k>/` with `model/` (weights only, no optimizer states),
`train_log.jsonl`, `val_metrics.json`, `generations.jsonl`, `manifest.json` and `done.json`.

## Results

| File | Holds |
|---|---|
| `results/training.json` | TODO: val loss curves, KL across length, seed nondeterminism |
| `results/benchmarks.csv` | TODO: raw and LC win rates, response lengths, MT-Bench turn 1/2 per model × method × seed |

**Findings:** TODO.

## Files

<details open>
<summary>Files</summary>

- [`config.py`](config.py): the methods and where the training files go
- [`bundle.py`](bundle.py): build the training and validation files from the pinned inputs

Planned:
- `setup.sh`, `train.sh`: GPU host setup and sequential run wrapper
- `verify.py`: data checksums, GPU check and smoke test
- `train.py`: single-run DPO trainer (black box)
- `generate.py`: benchmark generation on the GPU host
- `eval.py`: score pulled generations into `results/`
- `reproduce.py`: recompute and check `results/`

</details>

## Open questions for the team

1. SFT checkpoints: exact Hugging Face repos and commit SHAs for Qwen3 0.6B and 1.7B.
2. Trainer: off-the-shelf first (TRL) then from-scratch PyTorch, or both?
3. Seeds: 3 seeds (36 runs, as in the PAP) or 1 seed first (12 runs)?
4. Pairs over 1,024 tokens: truncate or drop?
5. Benchmark judge model for AlpacaEval 2.0, Arena-Hard-Auto and MT-Bench.
6. Checkpoints: keep weights on GPU / publish from laptop, or discard weights after `generate.py`?
