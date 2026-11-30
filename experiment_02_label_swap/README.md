# Experiment 2: label-swap training

**Question (Q2).** Does fixing the mislabeled pairs give a better model than dropping them (Selective DPO) or
keeping them (DPO)?

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 30, "rankSpacing": 28}}}%%
flowchart TD
    data[("ultrafeedback_binarized (train_prefs, test_prefs): full_dpo, validation<br/>auditdpo/panel (pairs.parquet): audit_dpo<br/>auditdpo/length-subsets: selective_dpo, rand50_dpo, len50_dpo, easylen50_dpo")] --> bundle["publish.py and bundle.py (laptop)<br/>auditdpo/dpo-training-sets, and the tar of training/"]
    bundle --> setup["GPU host: unpack, venv, pip install -r requirements.txt"]
    setup --> train["GPU host (paid): SFT, then DPO for each method from the SFT checkpoint, then generation"]
    train --> eval["judge_benchmarks.py (laptop, paid) and score_benchmarks.py<br/>rsync outputs back; judge and score AlpacaEval 2.0 and MT-Bench"]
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

Every training script takes the model as its argument, one of the two configurations in `training/config.py`:
`qwen3-0.6b` (one L4 on the GCP VM) or `qwen3-1.7b` (one 80 GB H100 or A100 on Vast.ai). Each configuration's `stages`
says what `run_all.py` runs: for 0.6B, SFT, the DPO arms, the 2-fold hardness check and generation; for 1.7B, SFT and
its upload to Hugging Face for now.

Train on the GPU host inside `tmux`:

```bash
cd ~/training_bundle
.venv/bin/python smoke_test.py qwen3-0.6b  # optional: a 16-pair check of SFT, per-pair DPO logging and 2-fold scoring
.venv/bin/python run_all.py qwen3-1.7b     # runs that model's stages
```

Or let a script do the setup and the run in one step:

| Machine | Command | What it does |
|---|---|---|
| Vast.ai | `./run_and_stop_vast.sh qwen3-1.7b` | checks the GPU and Python, creates the venv, writes W&B's `~/.netrc` from `/etc/secrets/forge`, starts the run in the tmux session `train` with its log in `out/run.log`, and returns; `AUTO_STOP=1` also stops the instance at the end |
| GCP VM | `AUTO_STOP=1 ./run_and_stop_gcp.sh qwen3-0.6b` | runs the stages with the log, then powers the VM off |

Reconnect with `tmux attach -t train` (Ctrl-b d leaves it running). A rerun of the same command resumes from the last
checkpoint. Copy `out/` off before you stop or destroy an instance.

On the GPU host, publish a finished SFT checkpoint to Hugging Face as `auditdpo/<model>-sft` (a write token in
`/etc/secrets/hf`), then pin the commit it logs as the model's `sft_model_repo` and `sft_model_revision` in
[`training/config.py`](training/config.py):

```bash
.venv/bin/python publish_sft.py qwen3-1.7b
```

Pull outputs back to your machine (no weights), compare the per-pair losses with Selective DPO's scores, and score:

```bash
rsync -avz --exclude='*.safetensors' gpu:~/training_bundle/out/ runs/exp2/
make experiment2:agreement_with_selective_dpo
```

Judge the pulled benchmark replies (paid). The judges use the panel's OpenRouter key, `/etc/secrets/open-router`; set
its credit limit first: the limit is the hard cap. Estimate the cost, run the 12-call smoke run, then the full run;
a rerun sends only the calls not done:

```bash
make experiment2:estimate_judging_cost
make experiment2:judge_smoke
make experiment2:judge_benchmarks
make experiment2:score_benchmarks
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
`train_log.jsonl`, `val_metrics.json`, `generations.jsonl`, `manifest.json` and `done.json`. A DPO run also writes
`pair_losses_train.parquet` (each training pair's loss at the step it was used) and `pair_losses_val.parquet`; the
2-fold check writes `out/<model>/hardness_2fold/seed<k>/pair_losses_heldout.parquet` (each pair's loss under the
model trained on the other half). A run stops before `done.json` unless each table has every pair exactly once, and
every checkpoint keeps the train rows so far, so a resumed run loses none. DPO's policy and reference keep fp32
weights with bf16 compute: in bf16 an update of 5e-6 (more than the DPO learning rate of 8e-7) cannot change 96.7%
of Qwen3-1.7B-Base's weight-matrix entries, and one of 2e-5 cannot change 87.0% [verified: |w| · 2⁻⁸ > update,
counted over the pinned weights on 2026-11-28]. The SFT checkpoints were trained with bf16 weights, as `sft.py`
still does.

## Results

| File | Holds |
|---|---|
| `results/training.json` | TODO: val loss curves, KL across length, seed nondeterminism |
| `results/benchmarks.csv` | per model × method × seed × judge: AlpacaEval's raw, discrete and LC win rates; MT-Bench turn 1, turn 2 and average; reply length per benchmark (tokens and characters, mean and sample std; MT-Bench per turn) and the share cut at the cap; calls missing or rejected; the cost of every attempt; whether every call was answered |
| [`results/selective_dpo_agreement.json`](results/selective_dpo_agreement.json) | agreement of our per-pair losses with Selective DPO's four released orders (Spearman's ρ; overlap, Jaccard and Cohen's κ of the hardest halves; a 95% pair-bootstrap interval for the Qwen2.5-7B order), next to Selective DPO's agreement with itself across seeds and base models |

**Findings:** TODO.

## Files

<details open>
<summary>Files</summary>

- [`config.py`](config.py): the methods, where the training files go, and the benchmark judges
- [`publish.py`](publish.py): build the training sets and publish them, one config per method
- [`bundle.py`](bundle.py): pack `training/` and the pointer to the published sets into the tar
- [`agreement_with_selective_dpo.py`](agreement_with_selective_dpo.py): compare the pulled per-pair losses with
  Selective DPO's scores
- [`training/`](training/): everything that runs on the GPU host, packed into the tar as it is
- [`alpaca_eval_protocol.py`](alpaca_eval_protocol.py): AlpacaEval 2.0's judging rules (prompt, answer order,
  preference, raw and length-controlled win rates), ported from its code at `cd543a1`
- [`benchmark_jobs.py`](benchmark_jobs.py): turn a run's pulled replies into its AlpacaEval and MT-Bench judge calls,
  checking each prompt against the pinned one
- [`estimate_judging_cost.py`](estimate_judging_cost.py): estimate the judges' cost with no call: one run with every
  reply at the 1,024-token cap, then each pulled run (`make experiment2:estimate_judging_cost`)
- [`judge_benchmarks.py`](judge_benchmarks.py) (paid): send every pulled run's calls to both judges, logging each
  attempt in `runs/exp2/eval/<judge>/`; a rerun sends only the calls not done (`make experiment2:judge_smoke`,
  12 calls on a stand-in reply, then `make experiment2:judge_benchmarks`)
- [`score_benchmarks.py`](score_benchmarks.py): score the logged replies into per-prompt tables
  (`runs/exp2/eval/judgments_<benchmark>.parquet`) and `results/benchmarks.csv`, per run and judge
  (`make experiment2:score_benchmarks`)
- [`mt_bench_protocol.py`](mt_bench_protocol.py): MT-Bench's single-answer grading (judge prompt per category and
  turn, the [[rating]] rule, turn-1, turn-2 and overall scores), ported from FastChat's code at `587d5cf`

Planned:
- `training/requirements.txt`: the training packages, installed with pip into a venv on the GPU host
- `training/` code (Python): SFT, DPO for each method and seed, and benchmark generation
- `reproduce.py`: recompute and check `results/`

</details>

## Open questions for the team

1. SFT checkpoints: exact Hugging Face repos and commit SHAs for Qwen3 0.6B and 1.7B.
2. Trainer: off-the-shelf first (TRL) then from-scratch PyTorch, or both?
3. Seeds: 3 seeds (36 runs, as in the PAP) or 1 seed first (12 runs)?
4. Pairs over 1,024 tokens: truncate or drop?
5. Benchmark judge model: GPT-4o and Grok 4.20 for AlpacaEval 2.0 and MT-Bench (team, 2026-11-29); which one gives
   the main numbers is still to be fixed in `docs/plan.md` before any result. Arena-Hard-Auto: not run for now.
6. Checkpoints: keep weights on GPU / publish from laptop, or discard weights after `generate.py`?
