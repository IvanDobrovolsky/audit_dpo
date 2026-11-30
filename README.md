# Are Hard Examples Hard or Mislabeled? An Analysis of Discarded Pairs in Direct Preference Optimization

## Abstract

Data selection methods for Direct Preference Optimization (DPO) often drop a large amount of costly and scarce
preference data. For example, Selective DPO removes the 50% of preference pairs that a model finds hardest to learn,
reporting increased performance. However, a high DPO loss can also indicate examples with incorrectly flipped labels,
or simply reflect sequence-length bias. We present Audit DPO, which identifies mislabeled preference data using a
judge panel. Furthermore, we decouple difficulty from verbosity using two length-controlled baselines: Len-50 (random
sampling matching Selective DPO’s length distribution) and Easy-Len-50 (Selective DPO difficulty filtering within each
length decile). We train on a Qwen3 model ladder (0.6B–1.7B) and evaluate on AlpacaEval 2.0 and MT-Bench. Our
results demonstrate when it is beneficial to relabel hard pairs rather than discarding them, and investigate if
Selective DPO’s gains are indeed from length bias.

## Research Questions

- **Q1:** How many of the dropped pairs are mislabeled, how many are contested between different preferences, and how
  many are actually hard?
- **Q2:** Does fixing the mislabeled pairs give a better model than dropping them (Selective DPO) or keeping them (Full DPO)?
- **Q3:** How much of the ranking, and of the gain, comes from response length?

## Pipeline

```mermaid
flowchart LR
    inputs[("Pinned inputs<br/>UltraFeedback, Selective DPO's scores, HelpSteer3")] --> panel["panel<br/>3 LLM judges, 100-pair author audit"]
    inputs --> length["length<br/>length vs hardness, 4 training subsets"]
    panel -- "auditdpo/panel" --> train["train<br/>6 training sets, GPU bundle"]
    length -- "auditdpo/length-subsets" --> train
    train -- "auditdpo/dpo-training-sets" --> gpu["train/gpu (GPU host)<br/>SFT, 6 DPO methods, 2-fold check, replies"]
    gpu --> eval["eval<br/>AlpacaEval 2.0 and MT-Bench judges"]
    eval -- "auditdpo/label-swap" --> analysis["analysis<br/>method differences, agreement, composition"]

    classDef step fill:#F4F1EB,stroke:#8C1515,color:#2E2D29
    class inputs,panel,length,train,gpu,eval,analysis step
    linkStyle default stroke:#B1040E
```

| Step | Answers | Make targets | Results in [`results/`](results/) |
|---|---|---|---|
| [`panel`](audit_dpo/panel/) | Q1 | `panel-judge` ($), `panel-audit`, `panel-rater`, `panel-score`, `panel-publish` | `panel_summary.json`, `panel_reliability.json`, `panel_audit.json` |
| [`length`](audit_dpo/length/) | Q3 (ranking) | `length-hardness`, `length-subsets`, `length-publish` | `length_hardness.json`, `length_subsets.json` |
| [`train`](audit_dpo/train/) | Q2, Q3 | `train-publish`, `train-bundle`; on the GPU host `run_all.py <model>` | |
| [`eval`](audit_dpo/eval/) | Q2, Q3 | `eval-smoke` ($), `eval-judge` ($), `eval-score`, `eval-publish` | `eval_benchmarks.csv` |
| [`analysis`](audit_dpo/analysis/) | Q2, Q3 (gain) | `analysis-comparison`, `analysis-agreement`, `analysis-composition` | `analysis_comparison.csv`, `analysis_agreement.json`, `analysis_composition.csv` |

($) spends money through the OpenRouter key; every `*-publish` target uploads to Hugging Face.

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

## Datasets and Models

### Third-party datasets

| Name | Revision | Licence |
|---|---|---|
| [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) | `3949bf5` | MIT |
| [openbmb/UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) | `40b4365` | MIT |
| [nvidia/HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3) | `f6d1457` | CC BY 4.0 |
| [auditdpo/selective-dpo-difficulty-scores](https://huggingface.co/datasets/auditdpo/selective-dpo-difficulty-scores) (a copy of [glorgao/SelectiveDPO](https://github.com/glorgao/SelectiveDPO) at `52653aa`) | `7a1fa93` | Apache-2.0 |
| [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | `8049631` | MIT |
| [lmarena-ai/arena-hard-auto-v0.1](https://huggingface.co/datasets/lmarena-ai/arena-hard-auto-v0.1) | `2a69efe` | Apache-2.0 |
| [tatsu-lab/alpaca_eval](https://huggingface.co/datasets/tatsu-lab/alpaca_eval) | `2edc6fa` | CC BY-NC 4.0 |

### Third-party models

| Name | Revision | Licence |
|---|---|---|
| [Qwen/Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | `da87bfb` | Apache-2.0 |
| [Qwen/Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) | `ea980cb` | Apache-2.0 |

### Third-party repositories

| Name | Revision | Licence |
|---|---|---|
| [github.com/tatsu-lab/alpaca_eval](https://github.com/tatsu-lab/alpaca_eval) | `cd543a1` | Apache-2.0 |
| [github.com/lm-sys/FastChat](https://github.com/lm-sys/FastChat) | `587d5cf` | Apache-2.0 |
| [github.com/lmarena/arena-hard-auto](https://github.com/lmarena/arena-hard-auto) | `3071ef9` | Apache-2.0 |
| [lmsys/mt-bench](https://huggingface.co/spaces/lmsys/mt-bench) Space | `a4b674c` | other |

### Released datasets

| Name | Revision | Licence |
|---|---|---|
| [auditdpo/panel](https://huggingface.co/datasets/auditdpo/panel) | `48c8ae4` | MIT |
| [auditdpo/length-subsets](https://huggingface.co/datasets/auditdpo/length-subsets) | `552b529` | MIT |
| [auditdpo/dpo-training-sets](https://huggingface.co/datasets/auditdpo/dpo-training-sets) | `170c3d0` | MIT |
| [auditdpo/label-swap](https://huggingface.co/datasets/auditdpo/label-swap) | `62c2fe0` | other (the benchmarks' own licences) |

### Released models

| Name | Revision | Licence |
|---|---|---|
| [auditdpo/qwen3-0.6b-sft](https://huggingface.co/auditdpo/qwen3-0.6b-sft) | `1107438` | Apache-2.0 |
| [auditdpo/qwen3-0.6b-full-dpo](https://huggingface.co/auditdpo/qwen3-0.6b-full-dpo) | not pinned yet | Apache-2.0 |
| [auditdpo/qwen3-0.6b-selective-dpo](https://huggingface.co/auditdpo/qwen3-0.6b-selective-dpo) | not pinned yet | Apache-2.0 |
| [auditdpo/qwen3-0.6b-audit-dpo](https://huggingface.co/auditdpo/qwen3-0.6b-audit-dpo) | not pinned yet | Apache-2.0 |
| [auditdpo/qwen3-0.6b-rand50-dpo](https://huggingface.co/auditdpo/qwen3-0.6b-rand50-dpo) | not pinned yet | Apache-2.0 |
| [auditdpo/qwen3-0.6b-len50-dpo](https://huggingface.co/auditdpo/qwen3-0.6b-len50-dpo) | not pinned yet | Apache-2.0 |
| [auditdpo/qwen3-0.6b-easylen50-dpo](https://huggingface.co/auditdpo/qwen3-0.6b-easylen50-dpo) | not pinned yet | Apache-2.0 |
| [auditdpo/qwen3-1.7b-sft](https://huggingface.co/auditdpo/qwen3-1.7b-sft) | `416063e` | Apache-2.0 |
| [auditdpo/qwen3-1.7b-full_dpo-seed42](https://huggingface.co/auditdpo/qwen3-1.7b-full_dpo-seed42) | `3c906ed` | not set |
| [auditdpo/qwen3-1.7b-selective_dpo-seed42](https://huggingface.co/auditdpo/qwen3-1.7b-selective_dpo-seed42) | `79f8209` | not set |
| [auditdpo/qwen3-1.7b-audit_dpo-seed42](https://huggingface.co/auditdpo/qwen3-1.7b-audit_dpo-seed42) | `6731f6c` | not set |
| [auditdpo/qwen3-1.7b-rand50_dpo-seed42](https://huggingface.co/auditdpo/qwen3-1.7b-rand50_dpo-seed42) | `48d2be9` | not set |
| [auditdpo/qwen3-1.7b-len50_dpo-seed42](https://huggingface.co/auditdpo/qwen3-1.7b-len50_dpo-seed42) | `715b037` | not set |
| [auditdpo/qwen3-1.7b-easylen50_dpo-seed42](https://huggingface.co/auditdpo/qwen3-1.7b-easylen50_dpo-seed42) | `42c3a95` | not set |

## Runtime and compute

| Type | Service and size | Work | Time | Cost | Status |
|---|---|---|---|---|---|
| API | OpenRouter: Claude Haiku 5.5, Gemini 3.1 Flash-Lite, Llama 3.3 70B | judge panel, 254,844 calls | 3 h | $38.87 | done |
| API | OpenRouter: GPT-4o, DeepSeek V3.1 | 1.7B benchmark judges, 13,506 calls, 14.7M prompt tokens | 17 min | $24.45 | done |
| API | OpenRouter: GPT-4o, DeepSeek V3.1 | 0.6B benchmark judges | | about $24 | in progress |
| GPU | Vast.ai, 1× H100 NVL | 1.7B SFT | 7.75 h | $26.82 | done |
| GPU | Vast.ai, 1× H100 PCIe | 1.7B DPO, six methods, and the 2-fold check | 16.1 h | about $46 | done |
| GPU | Vast.ai, 1× H100 NVL | 1.7B benchmark replies, 7 models | about 6 h | ? | done |
| GPU | Vast.ai, 1× A100 | 0.6B SFT, DPO, 2-fold check, replies | ? | ? | in progress |
| Tracking | W&B | training curves | | ? | |
| Storage | Hugging Face | 14 models (70.9 GB), 5 datasets (0.6 GB) | | free (public repos) | |

GPU commands: see the [GPU instructions](audit_dpo/train/gpu/README.md).

| Secret | File |
|---|---|
| OpenRouter API key | `/etc/secrets/open-router` |
| Hugging Face token | `/etc/secrets/hf` |
| W&B API key | `/etc/secrets/forge` |

## Notes

- 70 of the 60,679 training pairs have an empty answer in UltraFeedback itself (9 chosen, 61 rejected); they are kept.
- DPO's policy and reference keep fp32 weights with bf16 compute: in bf16 an update of 5e-6 (more than the DPO learning
  rate of 8e-7) cannot change 96.7% of Qwen3-1.7B-Base's weight-matrix entries, and one of 2e-5 cannot change 87.0%
  [verified: |w| · 2⁻⁸ > update, counted over the pinned weights on 2026-11-28].
- Task prompts are the ones from FLAN and FalseQA, and every other prompt counts as chat. A tie is a pair where GPT-4
  gave both answers the same score.
- `make reproduce` matches byte for byte on macOS arm64, where the results were computed. `eval_benchmarks.csv`
  and `analysis_comparison.csv` record numpy, scikit-learn and the platform, because the LC win rate's GroupKFold
  breaks ties by numpy's argsort, which can vary by platform; elsewhere those two files report `[differs]`.

## Future work

- More random seeds: the PAP plans three per model; we ran one (seed 42).
- Hyperparameter tuning: every method uses Selective DPO's recipe for Qwen2.5-7B (β 0.01, learning rate 8e-7,
  batch 128), with no search for Qwen3.
- Arena-Hard-Auto: its generation, judging and scoring code is in the repository and tested, but not run.
- Larger models, beyond Qwen3 0.6B and 1.7B.

## Project structure

<details open>
<summary>audit_dpo</summary>

- [`audit_dpo/`](audit_dpo/): Common code and pinned revisions
  - [`panel/`](audit_dpo/panel/): judge panel and the authors' audit
  - [`length/`](audit_dpo/length/): length vs hardness and the training subsets 
  - [`train/`](audit_dpo/train/): training sets and the bundle; [`gpu/`](audit_dpo/train/gpu/) is the GPU host's code
  - [`eval/`](audit_dpo/eval/): benchmark judges and scores
  - [`analysis/`](audit_dpo/analysis/): method comparisons
- [`annotations/`](annotations/): authors' audit labels and the audit draw
- [`results/`](results/): experiments result
- [`tests/`](tests/): testing coverage for all methods
- [`docs/`](docs/): documentation and references
- `data/` downloated datasets (git-ignored)
- `runs/` experiment outputs (git-ignored)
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
