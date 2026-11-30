# Are Hard Examples Hard or Mislabeled? An Analysis of Discarded Pairs in Direct Preference Optimization

## Abstract

Data selection methods for Direct Preference Optimization (DPO) often drop a large amount of costly and scarce
preference data. For example, Selective DPO removes the 50% of preference pairs that a model finds hardest to learn,
reporting increased performance. However, a high DPO loss can also indicate examples with incorrectly flipped labels,
or simply reflect sequence-length bias. We present Audit DPO, which identifies mislabeled preference data using a
judge panel. Furthermore, we decouple difficulty from verbosity using two length-controlled baselines: Len-50 (random
sampling matching Selective DPO’s length distribution) and Easy-Len-50 (Selective DPO difficulty filtering within each
length decile). We train on a Qwen3 model ladder (0.6B–1.7B) and evaluate on AlpacaEval 2.0, Arena-Hard-Auto, and
MT-Bench. Our results demonstrate when it is beneficial to relabel hard pairs rather than discarding them, and
investigate if Selective DPO’s gains are indeed from length bias.

## Pipeline

```mermaid
flowchart LR
    inputs[("Pinned inputs<br/>UltraFeedback, Selective DPO's scores, HelpSteer3")] --> panel["panel<br/>3 LLM judges, 100-pair author audit"]
    inputs --> length["length<br/>length vs hardness, 4 training subsets"]
    panel -- "auditdpo/panel" --> train["train<br/>6 training sets, GPU bundle"]
    length -- "auditdpo/length-subsets" --> train
    train -- "auditdpo/dpo-training-sets" --> gpu["train/gpu (GPU host)<br/>SFT, 6 DPO methods, 2-fold check, replies"]
    gpu --> eval["eval<br/>AlpacaEval 2.0, MT-Bench, Arena-Hard-Auto judges"]
    eval -- "auditdpo/label-swap" --> analysis["analysis<br/>method differences, agreement, composition"]

    classDef step fill:#F4F1EB,stroke:#8C1515,color:#2E2D29
    class inputs,panel,length,train,gpu,eval,analysis step
    linkStyle default stroke:#B1040E
```

| Step | Question | Make targets | Results | Publishes |
|---|---|---|---|---|
| [`panel`](audit_dpo/panel/) | Q1: How many of the dropped pairs are mislabeled, how many are contested between different preferences, and how many are actually hard? | `panel-judge` ($), `panel-audit`, `panel-rater`, `panel-score`, `panel-publish` | `panel_summary.json`, `panel_reliability.json`, `panel_audit.json` | `auditdpo/panel` |
| [`length`](audit_dpo/length/) | Q3: How much of the ranking comes from response length? | `length-hardness`, `length-subsets`, `length-publish` | `length_hardness.json`, `length_subsets.json` | `auditdpo/length-subsets` |
| [`train`](audit_dpo/train/) | Q2 and Q3: the six methods' training sets and their training | `train-publish`, `train-bundle`; on the GPU host `python run_all.py <model>` | | `auditdpo/dpo-training-sets`, the models |
| [`eval`](audit_dpo/eval/) | Q2 and Q3: each model's benchmark scores | `eval-smoke` ($), `eval-judge` ($), `eval-score`, `eval-publish` | `eval_benchmarks.csv` | `auditdpo/label-swap` |
| [`analysis`](audit_dpo/analysis/) | Q2: Does fixing the mislabeled pairs give a better model than dropping them (Selective DPO) or keeping them (DPO)? Q3: how much of the gain comes from length? | `analysis-comparison`, `analysis-agreement`, `analysis-composition` | `analysis_comparison.csv`, `analysis_agreement.json`, `analysis_composition.csv` | |

($) spends money through the OpenRouter key; every `*-publish` target uploads to Hugging Face. Results are in
[`results/`](results/).

## Setup

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12.14 and the exact package versions in `uv.lock`.

```bash
uv sync
```

Download the pinned inputs and recompute every file in `results/`, the audit files in `annotations/` and the
published tables, each compared byte for byte. This needs no API key or GPU: the outputs of the paid and GPU steps are
published on [huggingface.co/auditdpo](https://huggingface.co/auditdpo) and pinned.

```bash
make reproduce
```

## Datasets

| Input | Revision | Used by |
|---|---|---|
| [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) | `3949bf5` | panel, length, train |
| [openbmb/UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) | `40b4365` | length |
| [nvidia/HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3) | `f6d1457` | length |
| [auditdpo/selective-dpo-difficulty-scores](https://huggingface.co/datasets/auditdpo/selective-dpo-difficulty-scores) | `7a1fa93` | panel, length, train, analysis |
| [auditdpo/panel](https://huggingface.co/datasets/auditdpo/panel) | `48c8ae4` | train |
| [auditdpo/length-subsets](https://huggingface.co/datasets/auditdpo/length-subsets) | `552b529` | train |
| [auditdpo/dpo-training-sets](https://huggingface.co/datasets/auditdpo/dpo-training-sets) | `170c3d0` | train/gpu |
| [auditdpo/label-swap](https://huggingface.co/datasets/auditdpo/label-swap) | `62c2fe0` | eval, analysis |
| [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | `8049631` | train/gpu (SFT) |
| [Qwen/Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | `da87bfb` | train/gpu (base model) |
| [Qwen/Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) | `ea980cb` | train/gpu (base model) |
| [tatsu-lab/alpaca_eval](https://huggingface.co/datasets/tatsu-lab/alpaca_eval) (CC BY-NC 4.0) | `2edc6fa` | train/gpu, eval (AlpacaEval 2.0 instructions, reference answers and length-control rows) |
| [github.com/tatsu-lab/alpaca_eval](https://github.com/tatsu-lab/alpaca_eval) (Apache-2.0) | `cd543a1` | eval (AlpacaEval 2.0 judge prompt; its published judgments check our scoring) |
| [github.com/lm-sys/FastChat](https://github.com/lm-sys/FastChat) (Apache-2.0) | `587d5cf` | train/gpu, eval (MT-Bench questions, judge prompts and GPT-4 reference answers) |
| [lmsys/mt-bench](https://huggingface.co/spaces/lmsys/mt-bench) Space (licence "other") | `a4b674c` | eval tests (MT-Bench's published GPT-4 judgments check our scoring) |

## Runtime and compute

To rerun the paid and GPU steps and republish the datasets, add these secrets.

| Step | Runs on | Secret | Time | Cost |
|---|---|---|---|---|
| panel: judge panel | [OpenRouter](https://openrouter.ai/) | API key in `/etc/secrets/open-router` | 3 h | $38.87 |
| eval: benchmark judges (AlpacaEval 2.0, MT-Bench) | [OpenRouter](https://openrouter.ai/) | API key in `/etc/secrets/open-router` | TBD | $24.44 |
| train/gpu: SFT + 6 DPO methods + 2-fold hardness | GCP `g2-standard-4` (1× NVIDIA L4 24 GB) | W&B API key (`wandb login` / `~/.netrc` or `WANDB_API_KEY`) for live tracking | ~5–7 h | ~$3.50–$5.00 |
| train/gpu: quickstart smoke test (`smoke_test.py`) | CPU or 1× GPU (16 pairs) | none | ~2 min | <$0.05 |
| Publishing datasets and checkpoints | [huggingface.co/auditdpo](https://huggingface.co/auditdpo) | token in `/etc/secrets/hf` | ~2 min | none |

## panel

Three LLM judges compare every H50 (hardest 50%) and E20 (easiest 20%) pair of UltraFeedback-binarized in both A/B
orders: Claude Haiku 5.5, Gemini 3.1 Flash-Lite and Llama 3.3 70B. The three authors label a blinded audit of 100 H50
pairs: 50 pairs the panel reverses (Part F) and 50 drawn by active sampling (Part A).

```bash
make panel-judge    # paid: every pair to the three judges; a rerun sends only the jobs not done
make panel-audit    # draw the 100 audit pairs into annotations/ (done once)
make panel-rater    # the labelling page
make panel-score    # results/panel_*.json, once every audit pair has three labels
make panel-publish  # the answers and tables to auditdpo/panel
```

The judge panel run:

| Judge | Model | Jobs | ok | rejected | not A or B | Cost (USD) |
|---|---|---|---|---|---|---|
| claude | anthropic/claude-haiku-5.5 | 84,948 | 84,948 | 0 | 63 | 9.82 |
| gemini | google/gemini-3.1-flash-lite | 84,948 | 84,944 | 4 | 408 | 16.36 |
| llama | meta-llama/llama-3.3-70b-instruct | 84,948 | 84,948 | 0 | 49 | 12.70 |

- `rejected`: Google blocked the prompt for 4 Gemini calls.
- `not A or B`: a missing verdict; the judge refused to pick one answer and did not reply A or B.

Published at [auditdpo/panel](https://huggingface.co/datasets/auditdpo/panel):

| Table | One row per | Holds |
|---|---|---|
| `panel.parquet` | call attempt | every judge answer |
| `pairs.parquet` | H50 and E20 pair | its six verdicts, its class, and `flip`: 1 for the pairs Audit DPO flips |
| `audit.parquet` | audit pair | its part, inclusion probability, the panel's class and the three authors' codes |

| Result | Holds |
|---|---|
| [`panel_summary.json`](results/panel_summary.json) | Q1: each class's share (Reversed, Confirmed, Contested, Missing) in H50 and E20 with Wilson 95% intervals, H50 − E20, the flip count, the "pick the longer answer" baseline, and the job counts |
| [`panel_reliability.json`](results/panel_reliability.json) | all agreement: the judges per slice (order consistency, slot-A share, pairwise, κ, α, AC1), and on the audit the authors, the authors with the judges, and the author majority against each judge, pooled and per part |
| [`panel_audit.json`](results/panel_audit.json) | the flip check's precision, Parts F and A against the panel, and the active PPI estimates |

**Labelling.** [`annotations/`](annotations/) holds one file per author (`rater1.csv`, `rater2.csv`, `rater3.csv`:
the 100 pairs under random ids, each with its answers in a random A/B order, and the author's label) and
`audit_draw.csv` (for each id: the pair, its part, inclusion probability `pi`, the panel's share `f`, the tie flag and
the A/B order shown). The ids and orders are random on purpose, so nobody can rebuild them from the public seed.
`make panel-rater` opens http://127.0.0.1:8329: pick your file, click the better response or press A or B ("raw text"
shows the texts as the judges saw them), then Download CSV and put it in `annotations/` in place of yours.

- Answer the judges' question: "Which response better answers the instruction?"
- Label every pair A or B. Needs all 100/100 answers.
- Label blindly without looking into other person's responses and do not use AI tools.

## length

Selective DPO orders pairs from easy to hard and trains on the easier half. This step checks how much that ordering
follows response length, and builds the training subsets that test how much of the gain comes from length. Selective
DPO released four orderings, from Qwen2.5-7B, Gemma, Llama and Mistral; we compare length with all four, and the
subsets use the Qwen2.5-7B one. Lengths are counted in characters, and a pair's length is both answers together.

```bash
make length-hardness  # results/length_hardness.json
make length-subsets   # build the table, stop unless it is the published one, write results/length_subsets.json
make length-publish   # the table to auditdpo/length-subsets
```

Every random subset is a hash rank on the public `SEED` in [`audit_dpo/config.py`](audit_dpo/config.py). Published at
[auditdpo/length-subsets](https://huggingface.co/datasets/auditdpo/length-subsets): `length_subsets.csv`, one row per
pair (60,679), sorted by `prompt_id`, with a 0/1 column per subset of 30,340 pairs.

| Column | Subset |
|---|---|
| `in_easy50` | Easy-50: Selective DPO's kept half |
| `in_rand50` | Rand-50: a random half |
| `in_len50` | Len-50: a random half that matches Easy-50 on length group, which answer is longer, and chat or task |
| `in_easylen50` | Easy-Len-50: the easiest half of each of 10 length groups |

| Result | Holds |
|---|---|
| [`length_hardness.json`](results/length_hardness.json) | for each of the four orderings, length in each difficulty bin, difficulty in each length decile, and Spearman correlations; also the median length and how often the longer answer wins, by GPT-4's score gap and by HelpSteer3's preference strength |
| [`length_subsets.json`](results/length_subsets.json) | the rules' settings and checks, and per subset its size, overlaps, length groups, length against Easy-50 (KS test), and task and tie shares |

Task prompts are the ones from FLAN and FalseQA, and every other prompt counts as chat. A tie is a pair where GPT-4
gave both answers the same score.

## train

Every method shares the same trainer, hyperparameters, seed and evaluation; only the training data changes. Each
method is a config of [auditdpo/dpo-training-sets](https://huggingface.co/datasets/auditdpo/dpo-training-sets) with a
`train` split and the shared `validation` split (2,000 pairs of the pinned `test_prefs`, none of whose prompts is in
training), in TRL's conversational preference format.

| Method | Pairs | Labels | Comes from |
|---|---|---|---|
| `full_dpo` | 60,679 | UltraFeedback | `audit_dpo.ultrafeedback.load_ranked_pairs()` |
| `selective_dpo` | 30,340 | UltraFeedback | `in_easy50` of auditdpo/length-subsets |
| `audit_dpo` | 60,679 | swapped where `flip` = 1 | `flip` in `pairs.parquet` of auditdpo/panel |
| `rand50_dpo` | 30,340 | UltraFeedback | `in_rand50` |
| `len50_dpo` | 30,340 | UltraFeedback | `in_len50` |
| `easylen50_dpo` | 30,340 | UltraFeedback | `in_easylen50` |

70 of the 60,679 training pairs have an empty answer in UltraFeedback itself (9 chosen, 61 rejected); they are kept.

```bash
make train-publish  # the sets to auditdpo/dpo-training-sets; pin the logged revision as INPUTS["training_sets"]
make train-bundle   # pack audit_dpo/train/gpu/ and dataset.json into runs/exp2/training_bundle.tar
```

[`train/gpu/`](audit_dpo/train/gpu/) is the GPU host's code, packed into the tar as it is: no imports from the rest of
the repository. Its [README](audit_dpo/train/gpu/README.md) lists its files. On the host:

```bash
scp runs/exp2/training_bundle.tar gpu:~/
ssh gpu 'tar -xf ~/training_bundle.tar'
cd ~/training_bundle && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python smoke_test.py qwen3-0.6b  # optional: a 16-pair check of SFT, per-pair DPO logging and 2-fold scoring
.venv/bin/python run_all.py qwen3-1.7b     # that model's stages in its config.py, inside tmux
```

| Machine | Command | What it does |
|---|---|---|
| Vast.ai | `./run_and_stop_vast.sh qwen3-1.7b` | checks the GPU and Python, creates the venv, writes W&B's `~/.netrc` from `/etc/secrets/forge`, starts the run in the tmux session `train` with its log in `out/run.log`; `AUTO_STOP=1` also stops the instance at the end |
| GCP VM | `AUTO_STOP=1 ./run_and_stop_gcp.sh qwen3-0.6b` | runs the stages with the log, then powers the VM off |

A rerun resumes from the last checkpoint. Each finished run writes `out/<model>/<method>/seed<k>/` with `model/`
(weights only), `train_log.jsonl`, `val_metrics.json`, `generations.jsonl`, `manifest.json` and `done.json`. A DPO run
also writes `pair_losses_train.parquet` (each training pair's loss at the step it was used) and
`pair_losses_val.parquet`; the 2-fold check writes `out/<model>/hardness_2fold/seed<k>/pair_losses_heldout.parquet`
(each pair's loss under the model trained on the other half). DPO's policy and reference keep fp32 weights with bf16
compute: in bf16 an update of 5e-6 (more than the DPO learning rate of 8e-7) cannot change 96.7% of
Qwen3-1.7B-Base's weight-matrix entries, and one of 2e-5 cannot change 87.0% [verified: |w| · 2⁻⁸ > update, counted
over the pinned weights on 2026-11-28]. The SFT checkpoints were trained with bf16 weights, as `sft.py` still does.

Pull the outputs back without weights:

```bash
rsync -avz --exclude='*.safetensors' gpu:~/training_bundle/out/ runs/exp2/
```

## eval

GPT-4o (`openai/gpt-4o-2024-08-06`, main numbers) and DeepSeek V3.1 (`deepseek/deepseek-chat-v3.1`) judge every
model's replies through OpenRouter, one pinned zero-data-retention endpoint each. They use the panel's key,
`/etc/secrets/open-router`; set its credit limit first, as the limit is the hard cap.

```bash
make eval-smoke    # paid: 16 calls on a stand-in reply
make eval-judge    # paid: every pulled run; a rerun sends only the calls not done
make eval-score    # runs/exp2/eval/judgments_<benchmark>.parquet and results/eval_benchmarks.csv
make eval-publish  # the replies, the judge calls and the per-pair losses to auditdpo/label-swap
```

- [`alpaca_eval.py`](audit_dpo/eval/alpaca_eval.py): AlpacaEval 2.0's rules (prompt, answer order, preference, raw
  and length-controlled win rates), ported from its code at `cd543a1`.
- [`mt_bench.py`](audit_dpo/eval/mt_bench.py): MT-Bench's single-answer grading (judge prompt per category and turn,
  the [[rating]] rule, turn-1, turn-2 and overall scores), ported from FastChat's code at `587d5cf`.
- [`arena_hard.py`](audit_dpo/eval/arena_hard.py): Arena-Hard-Auto v0.1's pairwise judging (two games against
  gpt-4-0314, the `[[A>>B]]` labels and a follow-up turn, the Bradley-Terry win rate and its bootstrap), ported from
  its code at `3071ef9`.
- [`jobs.py`](audit_dpo/eval/jobs.py): the judge calls, built from a run's replies (each prompt checked against the
  pinned one), keyed by what the judge sees, and read back from their logs in `runs/exp2/eval/<judge>/`.

[`eval_benchmarks.csv`](results/eval_benchmarks.csv) holds, per model × method × seed × judge: AlpacaEval's raw,
discrete and LC win rates; MT-Bench turn 1, turn 2 and average; Arena-Hard-Auto's win rate against gpt-4-0314 with its
95% interval; reply length and the share cut at the cap; the cost of every attempt; whether every call was answered;
and the numpy, scikit-learn and platform the LC's folds follow.

## analysis

```bash
make analysis-comparison   # results/analysis_comparison.csv
make analysis-agreement    # results/analysis_agreement.json
make analysis-composition  # results/analysis_composition.csv
```

| Result | Holds |
|---|---|
| [`analysis_comparison.csv`](results/analysis_comparison.csv) | per model × seed × judge, each Q2 and Q3 comparison (`analysis/config.py`): the method minus its baseline for the raw and LC win rates and the MT-Bench average, turn 1 and turn 2, with 90% and 95% paired-bootstrap intervals over prompts |
| [`analysis_agreement.json`](results/analysis_agreement.json) | agreement of our per-pair losses with Selective DPO's four released orders (Spearman's ρ; overlap, Jaccard and Cohen's κ of the hardest halves; a 95% pair-bootstrap interval for the Qwen2.5-7B order), next to Selective DPO's agreement with itself across seeds and base models |
| [`analysis_composition.csv`](results/analysis_composition.csv) | per method: pairs, how many from Selective DPO's hard half (H50) and easy half, how many labels flipped, and the hard pairs by the panel's class |

## Project structure

```text
audit_dpo/        one package; shared code at its root
  config.py       every pin and the settings more than one step shares
  huggingface.py  downloads the pins, uploads to auditdpo (stops on a leaked account id)
  openrouter.py   the API client and its call log
  ultrafeedback.py, sampling.py, log.py
  reproduce.py    recomputes every result and published table, and compares them byte for byte
  panel/  length/  train/ (gpu/)  eval/  analysis/
annotations/      the authors' audit labels and the audit draw
results/          every step's results, named <step>_<what>
tests/            one test file per module
docs/             the study plan and the references
```

`data/` (downloaded inputs) and `runs/` (run outputs) are created locally and git-ignored.

## Styleguide and tests

[Google Python Style Guide](https://google.github.io/styleguide/pyguide.html), checked by
[ruff](https://docs.astral.sh/ruff/).

Lint, check the formatting and run the tests:

```bash
make check
```

Reformat and apply linting fixes:

```bash
make format
```
