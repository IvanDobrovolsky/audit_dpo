# Experiment 2: label-swap training

**Question (Q2).** Does fixing the mislabeled pairs give a better model than dropping them (Selective DPO) or
keeping them (DPO)?

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 30, "rankSpacing": 28}}}%%
flowchart TD
    data[("ultrafeedback_binarized (train_prefs, test_prefs): full_dpo, validation<br/>auditdpo/panel (pairs.parquet): audit_dpo<br/>auditdpo/length-subsets: selective_dpo, rand50_dpo, len50_dpo, easylen50_dpo")] --> bundle["publish.py and bundle.py (laptop)<br/>auditdpo/dpo-training-sets, and the tar of training/"]
    bundle --> setup["GPU host: unpack, venv, pip install -r requirements.txt"]
    setup --> train["GPU host (paid): SFT, then DPO for each method from the SFT checkpoint, then generation"]
    train --> eval["eval.py (laptop, paid)<br/>rsync outputs back; score AlpacaEval, Arena-Hard, MT-Bench"]
    eval --> results[("results/<br/>training.json, benchmarks.csv")]

    classDef step fill:#F4F1EB,stroke:#8C1515,color:#2E2D29
    class data,bundle,setup,train,eval,results step
    linkStyle default stroke:#B1040E
```

## Flow

1. **Laptop — publish the training sets once:** `publish.py` builds one set per method and the validation set from the
   pinned inputs and uploads them to [auditdpo/dpo-training-sets](https://huggingface.co/datasets/auditdpo/dpo-training-sets),
   one config per method; the commit it logs is set as `TRAINING_SETS_REVISION` in `config.py`.
2. **Laptop — build the bundle:** `bundle.py` packs `training/` and `dataset.json` (the repo, the revision and the method
   names) into `runs/exp2/training_bundle.tar`.
3. **GPU host — set up and train:** unpack the tar, create a `venv`, `pip install -r requirements.txt`, and run the
   training code; it loads each method with `load_dataset("auditdpo/dpo-training-sets", <method>, revision=...)`.
4. **GPU host → laptop — pull and score:** copy the generations back and score them into `results/`.

## Run

Publish the training sets once (token from `/etc/secrets/hf`), then set the logged revision in `config.py`:

```bash
make experiment2:publish
```

Build the bundle on your machine:

```bash
make experiment2:bundle
```

Copy the bundle to the GPU host once, unpack it and install the training packages there:

```bash
scp runs/exp2/training_bundle.tar gpu:~/
ssh gpu 'tar -xf ~/training_bundle.tar'
cd ~/training_bundle && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Train on the GPU host (`g2-standard-4`, 1× NVIDIA L4 24 GB) inside `tmux`:

```bash
cd ~/training_bundle
.venv/bin/python smoke_test.py             # verify SFT, per-pair DPO logging, and 2-fold scoring first
AUTO_STOP=1 ./run_and_stop.sh              # runs SFT, 6 DPO arms, 2-fold hardness, then powers off VM
```

Publish the shared SFT checkpoint to Hugging Face (`auditdpo/qwen3-0.6b-sft`, token in `/etc/secrets/hf`) so teammates
can reuse it without re-running SFT:

```bash
rsync -avz gpu:~/training_bundle/out/qwen3-0.6b/sft/seed42/ runs/exp2/qwen3-0.6b/sft/seed42/
make experiment2:publish_sft
```

Pull outputs back to your machine, run the hardness comparison against Selective DPO, and score:

```bash
rsync -avz --exclude='*.safetensors' gpu:~/training_bundle/out/ runs/exp2/
make experiment2:hardness
```

## Methods

Every method shares the same trainer, hyperparameters, seeds and evaluation; only the training data changes. Each
method is a config of [auditdpo/dpo-training-sets](https://huggingface.co/datasets/auditdpo/dpo-training-sets) with a
`train` split and the shared `validation` split, in TRL's conversational preference format: `prompt` is the user turn,
`chosen` and `rejected` the assistant turns, and `prompt_id` is UltraFeedback's.

| Method | Pairs | Labels | Comes from |
|---|---|---|---|
| `full_dpo` | 60,679 | UltraFeedback | `audit_dpo.ultrafeedback.load_ranked_pairs()` |
| `selective_dpo` | 30,340 | UltraFeedback | `in_easy50` in [auditdpo/length-subsets](https://huggingface.co/datasets/auditdpo/length-subsets) |
| `audit_dpo` | 60,679 | swapped where `flip` = 1 | `flip` in `pairs.parquet` on [auditdpo/panel](https://huggingface.co/datasets/auditdpo/panel) |
| `rand50_dpo` | 30,340 | UltraFeedback | `in_rand50` |
| `len50_dpo` | 30,340 | UltraFeedback | `in_len50` |
| `easylen50_dpo` | 30,340 | UltraFeedback | `in_easylen50` |

Validation split for loss and KL curves: pinned `test_prefs` from `HuggingFaceH4/ultrafeedback_binarized`, 2,000
pairs, none of whose prompts is in training.

70 of the 60,679 training pairs have an empty answer in UltraFeedback itself (9 chosen, 61 rejected); they are kept.

## Bundle layout

`training_bundle.tar` is self-contained: no imports from the repository and no API key. It holds [`training/`](training/) as
it is, and `dataset.json`:

```text
training_bundle/
├── README.md           # what the bundle holds
├── dataset.json        # auditdpo/dpo-training-sets, its pinned revision and the six method names
├── requirements.txt    # planned: the training packages, installed with pip into a venv
└── *.py                # planned: the training and generation code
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
- [`publish.py`](publish.py): build the training sets and publish them, one config per method
- [`bundle.py`](bundle.py): pack `training/` and the pointer to the published sets into the tar
- [`training/`](training/): everything that runs on the GPU host, packed into the tar as it is

Planned:
- `training/requirements.txt`: the training packages, installed with pip into a venv on the GPU host
- `training/` code (Python): SFT, DPO for each method and seed, and benchmark generation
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
