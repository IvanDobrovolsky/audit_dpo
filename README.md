# Are Hard Examples Hard or Mislabeled? An Analysis of Discarded Pairs in Direct Preference Optimization

<p align="center">
  <a href="https://web.stanford.edu/class/cs329h/">Stanford CS329H</a> ·
  <a href="docs/overview.md">Overview</a> ·
  <a href="docs/references.bib">References</a>
</p>

## Abstract

Data selection methods for Direct Preference Optimization (DPO) often drop a
large amount of costly and scarce preference data. For example, Selective DPO
removes the 50% of preference pairs that a model finds hardest to learn, and requires training multiple models to empirically find the hardest data. A pair is hard when the model prefers the rejected answer and gets a higher loss, which can also indicate a wrong label, a rater disagreement, or a longer rejected answer. We present Audit DPO, which identifies mislabeled preference data using a multi-provider LLM panel, reversing 13.9% of dropped pairs. Furthermore, we decouple difficulty from verbosity using two length-controlled baselines: Len-50 (random sampling matching Selective DPO’s length distribution) and Easy-Len-50 (Selective DPO difficulty filtering within each length decile). We train on a Qwen3 model ladder (0.6B, 1.7B, 8B) and evaluate on AlpacaEval 2 and MT-Bench, and Arena-Hard showing that Audit DPO appears to outperform Full DPO and trails Selective DPO. Finally, we show that within-length difficulty filtering, rather than length bias, appears to drive Selective DPO’s gains.

## Research questions

1. How many of the dropped preference pairs in Selective DPO are mislabeled, how many are contested, and how many are actually hard to learn?
2. Does fixing mislabeled pairs (Audit DPO, ours) result in a stronger model as compared to dropping them (Selective DPO) or keeping them (Full DPO)?
3. How much of the difficulty ranking and the performance gain in Selective DPO comes from response length bias?

## Study design

<p align="center">
  <img src="results/figure_overview.svg" alt="Study overview" width="100%">
</p>

## Training and evaluation pipeline

<p align="center">
  <img src="results/figure_engineering.svg" alt="Engineering system design" width="100%">
</p>

## Setup and results

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12.14 and the exact package versions in `uv.lock`.

```bash
uv sync
```

Quick start the project from pre-computed results. It does not require API and GPU compute: the outputs of those
experiments are published on [huggingface.co/auditdpo](https://huggingface.co/auditdpo) and only used as ground truth
for results calculation. The script might take around 16 minutes the first time and under a minute after that.

```bash
make reproduce
```

On Windows, if you don't have `make`, run:

```bash
uv run python -m audit_dpo.reproduce
```

The keys the API and GPU steps need, and the runs left, are in [`docs/qwen3-0.6b-runs.md`](docs/qwen3-0.6b-runs.md).

To reproduce every experiment and result individually, including those that require computationally-heavy experiments with API and GPU:

<details>
<summary>panel: the judge panel and the authors' audit</summary>

| Command | Output | What |
|---|---|---|
| `make panel-judge` | `runs/panel/<judge>.jsonl` | Claude, Gemini and Llama judge answer (paid) |
| `make panel-audit` | `annotations/` | 100 audit pairs for human annotation |
| `make panel-rater` | `annotations/<rater>.csv` | labelling page in a browser. Prompt, Answer A and answer B |
| `make panel-score` | [`panel_summary.json`](results/panel_summary.json), [`panel_reliability.json`](results/panel_reliability.json), [`panel_audit.json`](results/panel_audit.json), [`panel_difficulty_bins.csv`](results/panel_difficulty_bins.csv) | class shares, agreement, audit, verdicts per difficulty bin |
| `make panel-publish` | [`auditdpo/panel`](https://huggingface.co/datasets/auditdpo/panel) | answers and tables exported to Hugging Face |

</details>

<details>
<summary>length: length against difficulty, and the length-controlled subsets</summary>

| Command | Output | What |
|---|---|---|
| `make length-difficulty` | [`length_difficulty.json`](results/length_difficulty.json) | length vs difficulty split |
| `make length-subsets` | [`length_subsets.json`](results/length_subsets.json) | training subsets for length controlled training |
| `make length-publish` | [`auditdpo/length`](https://huggingface.co/datasets/auditdpo/length) | subset table exported to Hugging Face |

</details>

<details>
<summary>train: the training sets, the GPU host and the MLflow dashboards</summary>

| Command | Output | What |
|---|---|---|
| `make train-publish` | [`auditdpo/train`](https://huggingface.co/datasets/auditdpo/train) | the training sets |
| `make train-bundle` | `runs/training_bundle.tar` | Bundle GPU host's code |
| `python run_all.py <model>` | [`auditdpo/qwen3-*`](https://huggingface.co/auditdpo) | SFT, the DPO methods, 2-fold difficulty and replies on the GPU host |
| `make train-host HOST=root@<ip>:<port> CONFIG=<config>` (`METHODS=` for new methods only) | `runs/<model>/` | runs a configuration on the GPU host, waits, copies its outputs |
| `make train-dashboard` (`MODEL=qwen3-0.6b` for one model) | `runs/mlflow/` | each training run's logged curves, settings and benchmark scores as an MLflow dashboard, from its Hugging Face logs or the GPU host's latest copy |
| `make train-dashboard-ui` | http://127.0.0.1:5001 | the dashboards in a browser: pick Model training at the top of MLflow's sidebar |

</details>

<details>
<summary>eval: the benchmark replies, their judges and scores</summary>

| Command | Output | What |
|---|---|---|
| `make eval-pull` | `runs/` | the published replies and judge calls that `runs/` lacks |
| `make eval-judge` (`MODEL=qwen3-1.7b` for one model) | `runs/eval/<judge>/<run>.jsonl` | every judge call (paid) |
| `make eval-score` | [`eval_benchmarks.csv`](results/eval_benchmarks.csv) | benchmark scores |
| `make eval-publish` | [`auditdpo/eval`](https://huggingface.co/datasets/auditdpo/eval), `audit_dpo/train/gpu/pins.json` | replies and judge calls, read back and pinned |
| `make eval-state` (`MODEL=qwen3-0.6b` for one model) | the log | each model's runs, calls owed, pins and files not published, and its next command |

</details>

<details>
<summary>analysis: the comparisons of the results</summary>

| Command | Output | What |
|---|---|---|
| `make analysis-comparison` | [`analysis_comparison.csv`](results/analysis_comparison.csv) | measure method differences |
| `make analysis-agreement` | [`analysis_agreement.json`](results/analysis_agreement.json), [`analysis_rank_bins.csv`](results/analysis_rank_bins.csv) | our difficulty vs Selective DPO's comparison |
| `make analysis-composition` | [`analysis_composition.csv`](results/analysis_composition.csv) | what each training set holds |
| `make analysis-readings` | [`analysis_readings.csv`](results/analysis_readings.csv) | step 6's readings of Confirmed and Confirmed+Flipped DPO |
| `make analysis-direction` | [`analysis_direction.csv`](results/analysis_direction.csv) | each pair's Arena-Hard-Auto difference beside AlpacaEval LC's and MT-Bench's (Next steps 1 and 2) |

</details>

<details>
<summary>figures: the figures and the overview's result tables</summary>

| Command | Output | What |
|---|---|---|
| `make figures` | [`figure_overview.pdf`](results/figure_overview.pdf), [`.svg`](results/figure_overview.svg) | the study from the data to the benchmarks |
|  | [`figure_engineering.pdf`](results/figure_engineering.pdf), [`.svg`](results/figure_engineering.svg) | the Metaflow pipeline's steps (`make pipeline`) and what runs each |
|  | [`figure_difficulty_map.pdf`](results/figure_difficulty_map.pdf) | AI judges' verdicts along Selective DPO's difficulty order |
|  | [`figure_length.pdf`](results/figure_length.pdf) | how length shapes Selective DPO's ranking, and the length controls against Selective DPO |
|  | [`figure_audit.pdf`](results/figure_audit.pdf) | the authors' audit: the flips' precision, active PPI and the raters' reliability |
|  | [`figure_rank_agreement.pdf`](results/figure_rank_agreement.pdf) | our models' difficulty rank of each pair against Selective DPO's |
|  | [`figure_eval.pdf`](results/figure_eval.pdf) | each run's AlpacaEval 2 LC and MT-Bench scores against Full DPO's, for each size |
|  | [`docs/overview.md`](docs/overview.md) | its result tables, drawn from the results files |

</details>

<details>
<summary>report: the overview with every result</summary>

| Command | Output | What |
|---|---|---|
| `make report` | a page in the browser | [`docs/overview.md`](docs/overview.md) with every result drawn from `results/`, and the files out of date |

</details>

<details>
<summary>all: every step of one model as a Metaflow flow</summary>

| Command | Output | What |
|---|---|---|
| `make pipeline MODEL=qwen3-1.7b` (`PAY=True` to judge, `HOST=` `CONFIG=` `METHODS=` for a GPU host, `PUBLISH=True` to publish) | `.metaflow/` | `make data`, `eval-pull`, `train-host` with `HOST=`, `eval-judge` with `PAY=True`, `eval-score`, the analyses, `figures`, `eval-publish` with `PUBLISH=True`, `train-dashboard` and `eval-state`, as a Metaflow flow (macOS and Linux), each skipping the work done and checking it; not the panel or length steps |

</details>

## Datasets and models

<details>
<summary>Third-party datasets</summary>

| Name | Revision | Licence |
|---|---|---|
| [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) | `3949bf5` | MIT |
| [openbmb/UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) | `40b4365` | MIT |
| [nvidia/HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3) | `f6d1457` | CC BY 4.0 |
| [auditdpo/selective-dpo-difficulty-scores](https://huggingface.co/datasets/auditdpo/selective-dpo-difficulty-scores) (a copy of [glorgao/SelectiveDPO](https://github.com/glorgao/SelectiveDPO) at `52653aa`) | `3f2c378` | Apache-2.0 |
| [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | `8049631` | MIT |
| [lmarena-ai/arena-hard-auto-v0.1](https://huggingface.co/datasets/lmarena-ai/arena-hard-auto-v0.1) | `2a69efe` | Apache-2.0 |
| [tatsu-lab/alpaca_eval](https://huggingface.co/datasets/tatsu-lab/alpaca_eval) | `2edc6fa` | CC BY-NC 4.0 |

</details>

<details>
<summary>Third-party models</summary>

| Name | Revision | Licence |
|---|---|---|
| [Qwen/Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | `da87bfb` | Apache-2.0 |
| [Qwen/Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) | `ea980cb` | Apache-2.0 |
| [Qwen/Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base) | `49e3418` | Apache-2.0 |

</details>

<details>
<summary>Third-party repositories</summary>

| Name | Revision | Licence | Ported in |
|---|---|---|---|
| [github.com/tatsu-lab/alpaca_eval](https://github.com/tatsu-lab/alpaca_eval) | `cd543a1` | Apache-2.0 | [`audit_dpo/eval/alpaca_eval.py`](audit_dpo/eval/alpaca_eval.py) |
| [github.com/lm-sys/FastChat](https://github.com/lm-sys/FastChat) | `587d5cf` | Apache-2.0 | [`audit_dpo/eval/mt_bench.py`](audit_dpo/eval/mt_bench.py) |
| [github.com/lmarena/arena-hard-auto](https://github.com/lmarena/arena-hard-auto) | `3071ef9` | Apache-2.0 | [`audit_dpo/eval/arena_hard.py`](audit_dpo/eval/arena_hard.py) |
| [github.com/numpy/numpy](https://github.com/numpy/numpy) | `v2.5.3` | BSD-3-Clause | [`audit_dpo/eval/alpaca_eval.py`](audit_dpo/eval/alpaca_eval.py): `tie_order`, numpy's argsort order of equal keys |
| [huggingface.co/spaces/lmsys/mt-bench](https://huggingface.co/spaces/lmsys/mt-bench) | `a4b674c` | other, no terms stated; read by tests only, not redistributed | |

</details>

<details>
<summary>Released datasets</summary>

| Name | Revision | Licence |
|---|---|---|
| [auditdpo/panel](https://huggingface.co/datasets/auditdpo/panel) | `f29929f` | MIT; built with Llama |
| [auditdpo/length](https://huggingface.co/datasets/auditdpo/length) | `a665c79` | MIT |
| [auditdpo/train](https://huggingface.co/datasets/auditdpo/train) | `bc22e07` | MIT; built with Llama |
| [auditdpo/eval](https://huggingface.co/datasets/auditdpo/eval) | `eval` in [`pins.json`](audit_dpo/train/gpu/pins.json) | CC BY-NC 4.0, as AlpacaEval 2.0's prompts; MT-Bench's are Apache-2.0 |

</details>

<details>
<summary>Released models: Qwen3-0.6B</summary>

| Name | Revision | Licence |
|---|---|---|
| [auditdpo/qwen3-0.6b-sft](https://huggingface.co/auditdpo/qwen3-0.6b-sft) | `1107438` | Apache-2.0 |
| [auditdpo/qwen3-0.6b-full-dpo](https://huggingface.co/auditdpo/qwen3-0.6b-full-dpo) | `0e2f26b` | Apache-2.0 |
| [auditdpo/qwen3-0.6b-selective-dpo](https://huggingface.co/auditdpo/qwen3-0.6b-selective-dpo) | `1d82ed9` | Apache-2.0 |
| [auditdpo/qwen3-0.6b-audit-dpo](https://huggingface.co/auditdpo/qwen3-0.6b-audit-dpo) | `bb75f55` | Apache-2.0, built with Llama |
| [auditdpo/qwen3-0.6b-rand-50-dpo](https://huggingface.co/auditdpo/qwen3-0.6b-rand-50-dpo) | `925cc63` | Apache-2.0 |
| [auditdpo/qwen3-0.6b-len-50-dpo](https://huggingface.co/auditdpo/qwen3-0.6b-len-50-dpo) | `7d6af0e` | Apache-2.0 |
| [auditdpo/qwen3-0.6b-easy-len-50-dpo](https://huggingface.co/auditdpo/qwen3-0.6b-easy-len-50-dpo) | `d8a29c1` | Apache-2.0 |
| [auditdpo/qwen3-0.6b-confirmed-dpo](https://huggingface.co/auditdpo/qwen3-0.6b-confirmed-dpo) | `4ce6709` | Apache-2.0, built with Llama |
| [auditdpo/qwen3-0.6b-confirmed-flipped-dpo](https://huggingface.co/auditdpo/qwen3-0.6b-confirmed-flipped-dpo) | `cdd54c4` | Apache-2.0, built with Llama |

</details>

<details>
<summary>Released models: Qwen3-1.7B</summary>

| Name | Revision | Licence |
|---|---|---|
| [auditdpo/qwen3-1.7b-sft](https://huggingface.co/auditdpo/qwen3-1.7b-sft) | `416063e` | Apache-2.0 |
| [auditdpo/qwen3-1.7b-full-dpo](https://huggingface.co/auditdpo/qwen3-1.7b-full-dpo) | `3c906ed` | Apache-2.0 |
| [auditdpo/qwen3-1.7b-selective-dpo](https://huggingface.co/auditdpo/qwen3-1.7b-selective-dpo) | `79f8209` | Apache-2.0 |
| [auditdpo/qwen3-1.7b-audit-dpo](https://huggingface.co/auditdpo/qwen3-1.7b-audit-dpo) | `6731f6c` | Apache-2.0, built with Llama |
| [auditdpo/qwen3-1.7b-rand-50-dpo](https://huggingface.co/auditdpo/qwen3-1.7b-rand-50-dpo) | `48d2be9` | Apache-2.0 |
| [auditdpo/qwen3-1.7b-len-50-dpo](https://huggingface.co/auditdpo/qwen3-1.7b-len-50-dpo) | `715b037` | Apache-2.0 |
| [auditdpo/qwen3-1.7b-easy-len-50-dpo](https://huggingface.co/auditdpo/qwen3-1.7b-easy-len-50-dpo) | `42c3a95` | Apache-2.0 |
| [auditdpo/qwen3-1.7b-confirmed-dpo](https://huggingface.co/auditdpo/qwen3-1.7b-confirmed-dpo) | `c1f88b8` | Apache-2.0, built with Llama |
| [auditdpo/qwen3-1.7b-confirmed-flipped-dpo](https://huggingface.co/auditdpo/qwen3-1.7b-confirmed-flipped-dpo) | `c46c406` | Apache-2.0, built with Llama |

</details>

<details>
<summary>Released models: Qwen3-8B</summary>

| Name | Revision | Licence |
|---|---|---|
| [auditdpo/qwen3-8b-sft](https://huggingface.co/auditdpo/qwen3-8b-sft) | `9e80e75` | Apache-2.0 |
| [auditdpo/qwen3-8b-full-dpo](https://huggingface.co/auditdpo/qwen3-8b-full-dpo) | `d67f085` | Apache-2.0 |
| [auditdpo/qwen3-8b-selective-dpo](https://huggingface.co/auditdpo/qwen3-8b-selective-dpo) | `d2b730b` | Apache-2.0 |
| [auditdpo/qwen3-8b-audit-dpo](https://huggingface.co/auditdpo/qwen3-8b-audit-dpo) | `fd8100b` | Apache-2.0, built with Llama |

</details>

The upstream licence texts are in [`LICENSES/`](LICENSES/).

## Runtime and compute

<details>
<summary>API</summary>

| Work | Service and size | Time | Cost |
|---|---|---|---|
| judge panel, 254,844 calls | OpenRouter: Claude Haiku 5.5, Gemini 3.1 Flash-Lite, Llama 3.3 70B | 3 h | $38.87 |
| 1.7B benchmark judges, 13,506 calls, 14.7M prompt tokens | OpenRouter: GPT-4o, DeepSeek V3.1 | 17 min | $24.44 |
| 0.6B benchmark judges, 13,502 calls, 14.7M prompt tokens | OpenRouter: GPT-4o, DeepSeek V3.1 | 18 min | $24.67 |
| 1.7B Confirmed DPO and Confirmed+Flipped DPO benchmark judge, 1,930 calls, 2.1M prompt tokens | OpenRouter: GPT-4o | 7 min | $5.94 |
| second benchmark judge for all 16 runs, 15,434 calls, 16.9M prompt tokens | OpenRouter: DeepSeek V4.1 Flash | 9 min | $2.28 |
| 1.7B benchmark judge, 8,683 calls, 9.4M prompt tokens | OpenAI API, Flex: GPT-6 Luna | 10 min | $0.60 |
| 1.7B Arena-Hard-Auto judge, 9,423 calls, 15.3M prompt tokens | OpenAI API, Flex: GPT-6 Luna | 37 min | $1.63 |
| 1.7B Arena-Hard-Auto second judge, 9,020 calls, 14.7M prompt tokens | OpenRouter: DeepSeek V4.1 Flash | 34 min | $6.01 |
| 0.6B benchmark judge, 8,681 calls, 9.5M prompt tokens | OpenAI API, Flex: GPT-6 Luna | 12 min | $0.61 |
| 0.6B Confirmed DPO and Confirmed+Flipped DPO second benchmark judge, 1,930 calls, 2.2M prompt tokens | OpenRouter: DeepSeek V4.1 Flash | 1 min | $0.30 |
| 1.7B third benchmark judge, 8,683 calls, 9.7M prompt tokens | OpenRouter: Hy4 Flash | 11 min | $0.46 |
| 1.7B Arena-Hard-Auto third judge, 9,017 calls, 14.8M prompt tokens | OpenRouter: Hy4 Flash | 80 min | $1.94 |
| 0.6B third benchmark judge, 8,681 calls, 9.8M prompt tokens | OpenRouter: Hy4 Flash | 11 min | $0.46 |
| 0.6B Arena-Hard-Auto judge, 9,486 calls, 17.3M prompt tokens | OpenAI API, Flex: GPT-6 Luna | 40 min | $1.80 |
| 0.6B Arena-Hard-Auto second judge, 9,015 calls, 16.7M prompt tokens | OpenRouter: DeepSeek V4.1 Flash | 33 min | $6.14 |
| 0.6B Arena-Hard-Auto third judge, 9,013 calls, 16.9M prompt tokens | OpenRouter: Hy4 Flash | 94 min | $2.02 |
| leaderboard check: six AlpacaEval leaderboard models' replies, 4,827 calls, 5.4M prompt tokens | OpenAI API, Flex: GPT-6 Luna | 5 min | $0.32 |
| development runs: earlier test panels, a resend of 520 answers, judge trials | OpenRouter | about 30 min | $5.11 |

</details>

<details>
<summary>GPU</summary>

| Work | Service and size | Time | Cost |
|---|---|---|---|
| 1.7B SFT | Vast.ai, 1× H100 NVL | 7.75 h | $28.42 |
| 1.7B DPO, six methods, and the 2-fold check | Vast.ai, 1× H100 PCIe | 16.1 h | $50.36 |
| 1.7B benchmark replies, 7 models | Vast.ai, 1× H100 NVL | about 6 h | $25.92 |
| 0.6B SFT, DPO, 2-fold check, replies | Vast.ai ($24.68) and GCP ($27.94); SFT on 1× L4, DPO and the 2-fold check on 1× A100-SXM4-80GB | about 46 h | $52.62 |
| 1.7B Confirmed DPO and Confirmed+Flipped DPO, training and replies | Vast.ai, 1× H100 PCIe | about 6 h | $14.30 |
| 0.6B Confirmed DPO and Confirmed+Flipped DPO, training and replies | Vast.ai, 1× A100-SXM4-80GB | about 6 h | $11.75 |
| 0.6B Arena-Hard-Auto replies, 9 models | Vast.ai, 1× A100-SXM4-80GB | about 25 h | $33.14 |
| 8B SFT, a first attempt lost when its interruptible host was outbid | Vast.ai, 1× B200 | pending | pending |
| 8B SFT timing test, SFT, reference log-probs and Full DPO to step 364 | Vast.ai, 1× B200 | 10.67 h | $122.44 |
| 8B Full DPO from step 297, Selective DPO and Audit DPO | Vast.ai, 1× B200 | about 7 h | pending |

</details>

<details>
<summary>CPU</summary>

| Work | Service and size | Time | Cost |
|---|---|---|---|
| `make reproduce`: every result recomputed | laptop, Apple M1 Max, 32 GB | about 16 min | free |
| `make reproduce` again: the scores and bootstraps read back from `runs/cache/` | laptop, Apple M1 Max, 32 GB | about 30 s | free |

</details>

<details>
<summary>Storage</summary>

| Stored | Service | Cost |
|---|---|---|
| 22 models (204.3 GB), 5 datasets (1.1 GB) | Hugging Face | free |

</details>

GPU commands: see the
[GPU instructions](audit_dpo/train/gpu/README.md).

Secrets for the paid and publishing steps

| Secret | File |
|---|---|
| OpenRouter API key | `/etc/secrets/open-router` |
| OpenAI API key | `/etc/secrets/openai` |
| Hugging Face token | `/etc/secrets/hf` |

## Project structure

<details open>
<summary>audit_dpo</summary>

- [`audit_dpo/`](audit_dpo/): Common code and pinned revisions
  - [`panel/`](audit_dpo/panel/): judge panel and the authors' audit
  - [`length/`](audit_dpo/length/): length vs difficulty and the training subsets 
  - [`train/`](audit_dpo/train/): training sets and the bundle; [`gpu/`](audit_dpo/train/gpu/) is the GPU host's code
  - [`eval/`](audit_dpo/eval/): benchmark judges and scores
  - [`analysis/`](audit_dpo/analysis/): method comparisons
  - [`figures/`](audit_dpo/figures/): the paper's figures, one script each
- [`annotations/`](annotations/): authors' audit labels and the audit draw
- [`results/`](results/): results
- [`notebooks/`](notebooks/): marimo notebooks with reports and experiments
- [`tests/`](tests/): testing coverage for all methods
- [`docs/`](docs/): documentation and references
- `data/` downloaded datasets (git-ignored)
- `runs/` run outputs (git-ignored)
</details>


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
