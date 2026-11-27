# Experiment 2: label-swap training

**Question (Q2).** Does fixing the mislabeled pairs give a better model than dropping them (Selective DPO) or
keeping them (DPO)?

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 28, "rankSpacing": 36}}}%%
flowchart TD
    subgraph L1["1. Laptop — prepare"]
        direction LR
        data[("UF (train_prefs, test_prefs): dpo, val<br/>Exp 1 auditdpo/panel pairs.parquet flip: audit_dpo<br/>Exp 3 length-subsets: selective_dpo, rand50, len50, easylen50")] --> bundle["bundle.py"] --> pkg[("training_bundle.tar")]
    end

    subgraph L2["2. GPU host — train (no keys)"]
        direction LR
        setup["setup.sh + verify.py"] --> train["train.sh --model MODEL"] --> gen["generate.py"] --> out[("out/model/method/seed/")]
    end

    subgraph L3["3. Laptop — score"]
        direction LR
        pulled[("runs/exp2/")] --> eval["eval.py"] --> results[("results/")]
    end

    L1 -->|"scp and unpack"| L2
    L2 -->|"rsync"| L3

    classDef step fill:#F4F1EB,stroke:#8C1515,color:#2E2D29
    classDef paid fill:#F4F1EB,stroke:#E04E39,stroke-width:3px,color:#2E2D29
    class data,bundle,pkg,setup,out,pulled,results step
    class train,gen,eval paid
    linkStyle default stroke:#B1040E
    style L1 fill:#FAF8F5,stroke:#D5CFC4,color:#2E2D29
    style L2 fill:#FAF8F5,stroke:#D5CFC4,color:#2E2D29
    style L3 fill:#FAF8F5,stroke:#D5CFC4,color:#2E2D29
```

## Flow

1. **Laptop — build the bundle:** `bundle.py` pulls pinned inputs, formats the training and validation tables, writes
   SHA-256 checksums and the git commit into `manifest.json`, and packs `runs/training_bundle.tar`.
2. **Laptop → GPU — ship and set up (no secrets on GPU):** `scp` the tar, unpack it, and run `setup.sh` to create
   `.venv`, install pinned packages, download the pinned SFT checkpoints, and run `verify.py` (checksums, GPU/bf16,
   short smoke test).
3. **GPU — train and generate:** `train.sh --model <name>` runs the trainer as a fixed black box over every
   `(method, seed)` in `config.py`, skipping finished runs, then `generate.py` produces benchmark completions.
4. **GPU → Laptop — pull and score:** `rsync` logs, metrics and generations back; `eval.py` scores them locally into
   `results/`.

## Run

Build the bundle on your machine:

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

Every method shares the same trainer, hyperparameters, seeds and evaluation (`config.py`); only the training data
changes.

| Method | Pairs | Labels | Comes from |
|---|---|---|---|
| `dpo` | 60,679 | UltraFeedback | `audit_dpo.ultrafeedback.load_ranked_pairs()` |
| `selective_dpo` | 30,340 | UltraFeedback | `in_easy50` in [auditdpo/length-subsets](https://huggingface.co/datasets/auditdpo/length-subsets) |
| `audit_dpo` | 60,679 | swapped where `flip` = 1 | `flip` in `pairs.parquet` on [auditdpo/panel](https://huggingface.co/datasets/auditdpo/panel) |
| `rand50` | 30,340 | UltraFeedback | `in_rand50` |
| `len50` | 30,340 | UltraFeedback | `in_len50` |
| `easylen50` | 30,340 | UltraFeedback | `in_easylen50` |

Validation split for loss and KL curves: pinned `test_prefs` from `HuggingFaceH4/ultrafeedback_binarized`.

## Bundle layout

`training_bundle.tar` is self-contained (zero imports from `audit_dpo/`, zero API or HF keys):

```text
training_bundle/
├── setup.sh            # create .venv, install requirements.txt, pull pinned SFT models, run verify.py
├── train.sh            # run train.py and generate.py for --model <name> over all methods × seeds
├── requirements.txt    # exported from uv.lock (--only-group train)
├── manifest.json       # git SHA, row/flip counts, SHA-256 of every file in data/
├── config.py           # pinned SFT checkpoints, methods, seeds, shared hyperparameters
├── verify.py           # check data SHA-256, CUDA/bf16/VRAM and a short smoke step
├── train.py            # black box: (data, model, method, seed) -> out/<model>/<method>/seed<k>/
├── generate.py         # benchmark generations (AlpacaEval 2.0, Arena-Hard-Auto, MT-Bench)
└── data/
    ├── pairs.parquet   # 60,679 formatted training pairs
    ├── val.parquet     # validation pairs (test_prefs)
    └── methods.parquet # prompt_id, 6 method masks, flip flag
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
<summary>Planned files</summary>

- `config.py`: pinned SFT models, methods, seeds and shared hyperparameters
- `bundle.py`: build `runs/training_bundle.tar` on your machine (only script importing `audit_dpo/`)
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
