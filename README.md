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

```mermaid
flowchart LR
    data[("Datasets on Hugging Face")] --> exp1["Experiment 1<br/>judge panel"]
    data --> exp3["Experiment 3<br/>length vs hardness"]
    exp1 --> exp2["Experiment 2<br/>DPO training"]
    exp3 --> exp2

    classDef step fill:#F4F1EB,stroke:#8C1515,color:#2E2D29
    class data,exp1,exp2,exp3 step
    linkStyle default stroke:#B1040E
```
## Experiments

| Experiment | Question | Details |
|---|---|---|
| Experiment 1. Judge panel | Q1: How many of the dropped pairs are mislabeled, how many are contested between different preferences, and how many are actually hard? | [README](experiment_01_judge_panel/README.md) |
| Experiment 2. DPO training | Q2: Does fixing the mislabeled pairs give a better model than dropping them (Selective DPO) or keeping them (DPO)? | [README](experiment_02_label_swap/README.md) |
| Experiment 3. Length vs hardness | Q3: How much of the ranking, and of the gain, comes from response length? | [README](experiment_03_length_vs_hardness/README.md) |

## Setup

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12.14 and the exact package versions in `uv.lock`.

```bash
uv sync
```

Downloads the datasets and reproduces every result. This step does not require API and GPU compute: the
outputs of those experiments are published on [huggingface.co/auditdpo](https://huggingface.co/auditdpo) and only used as ground truth for results calculation. 

```bash
make reproduce
```

## Datasets

| Input | Revision | Used by |
|---|---|---|
| [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) | `3949bf5` | Experiments 1, 2 and 3 |
| [openbmb/UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) | `40b4365` | Experiment 3 |
| [nvidia/HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3) | `f6d1457` | Experiment 3 |
| [auditdpo/selective-dpo-difficulty-scores](https://huggingface.co/datasets/auditdpo/selective-dpo-difficulty-scores) | `7a1fa93` | Experiments 1, 2 and 3 |
| [auditdpo/panel](https://huggingface.co/datasets/auditdpo/panel) | `48c8ae4` | Experiments 1 and 2 |
| [auditdpo/length-subsets](https://huggingface.co/datasets/auditdpo/length-subsets) | `552b529` | Experiments 2 and 3 |
| [auditdpo/dpo-training-sets](https://huggingface.co/datasets/auditdpo/dpo-training-sets) | `170c3d0` | Experiment 2 |
| [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | `8049631` | Experiment 2 (SFT) |
| [Qwen/Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | `da87bfb` | Experiment 2 (base model) |
| [tatsu-lab/alpaca_eval](https://huggingface.co/datasets/tatsu-lab/alpaca_eval) (CC BY-NC 4.0) | `2edc6fa` | Experiment 2 (AlpacaEval 2.0 reference answers and length-control rows) |
| [github.com/tatsu-lab/alpaca_eval](https://github.com/tatsu-lab/alpaca_eval) (Apache-2.0) | `cd543a1` | Experiment 2 (AlpacaEval 2.0 judge prompt; its published judgments check our scoring) |
| [github.com/lm-sys/FastChat](https://github.com/lm-sys/FastChat) (Apache-2.0) | `587d5cf` | Experiment 2 (MT-Bench questions, judge prompts and GPT-4 reference answers) |
| [lmsys/mt-bench](https://huggingface.co/spaces/lmsys/mt-bench) Space (licence "other") | `a4b674c` | Experiment 2 tests (MT-Bench's published GPT-4 judgments check our scoring) |


## Runtime and compute

To recreate full experiments from scratch including API calls, GPU compute and to re-publish datasets, add the following secrets

| Step | Runs on | Secret | Time | Cost |
|---|---|---|---|---|
| Experiment 1: judge panel | [OpenRouter](https://openrouter.ai/) | API key in `/etc/secrets/open-router` | 3 h | $38.87 |
| Experiment 2: benchmark judges (AlpacaEval 2.0, MT-Bench) | [OpenRouter](https://openrouter.ai/) | API key in `/etc/secrets/open-router-eval` | TBD | `make experiment2:estimate_judging_cost` |
| Experiment 2: SFT + 6 DPO arms + 2-fold hardness | GCP `g2-standard-4` (1× NVIDIA L4 24 GB) | W&B API key (`wandb login` / `~/.netrc` or `WANDB_API_KEY`) for live tracking | ~5–7 h | ~$3.50–$5.00 |
| Experiment 2: quickstart smoke test (`smoke_test.py`) | CPU or 1× GPU (16 pairs) | none | ~2 min | <$0.05 |
| Publishing datasets and SFT checkpoint | [huggingface.co/auditdpo](https://huggingface.co/auditdpo) | token in `/etc/secrets/hf` | ~2 min | none |

## Scripts to paper results

| Paper question / artifact | Script / Make target | Output |
|---|---|---|
| Q1: panel reversal shares, author audit, Active PPI | `make experiment1:reproduce` (`score.py`) | `experiment_01_judge_panel/results/{summary,reliability,audit}.json` |
| Q3: length vs hardness across 4 selectors & HelpSteer3 | `make experiment3:reproduce` (`length_vs_hardness.py`, `build_subsets.py`) | `experiment_03_length_vs_hardness/results/{length_vs_hardness,length_subsets}.json` |
| Q2 & Q3: SFT + 6 DPO arms + per-pair losses & KL | `make experiment2:bundle` → GPU `run_all.py` (quickstart: `smoke_test.py`) | `out/qwen3-0.6b/<method>/seed42/{val_metrics.json,pair_losses_*.parquet}` |
| Q2 & Q3: AlpacaEval 2.0 and MT-Bench scores per arm and judge | `make experiment2:judge_benchmarks` (paid), then `make experiment2:score_benchmarks` | `experiment_02_label_swap/results/benchmarks.csv`, `runs/exp2/eval/judgments_*.parquet` |
| Agreement of our per-pair losses with Selective DPO's scores (beyond the PAP) | `make experiment2:agreement_with_selective_dpo` (`agreement_with_selective_dpo.py`) | `experiment_02_label_swap/results/selective_dpo_agreement.json` |


## Project structure

<details open>
<summary>Folders</summary>

- [`audit_dpo/`](audit_dpo/): code and pins every experiment shares
- [`experiment_01_judge_panel/`](experiment_01_judge_panel/): Experiment 1
- [`experiment_02_label_swap/`](experiment_02_label_swap/): Experiment 2
- [`experiment_03_length_vs_hardness/`](experiment_03_length_vs_hardness/): Experiment 3
- [`tests/`](tests/): one test file per module
- [`docs/`](docs/): the study plan and the references

</details>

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
