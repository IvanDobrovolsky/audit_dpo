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
%%{init: {"flowchart": {"wrappingWidth": 260, "nodeSpacing": 30, "rankSpacing": 40}}}%%
flowchart LR
    data[("Datasets on Hugging Face")] --> exp1["Experiment 1: judge panel<br/>are the dropped pairs mislabeled?"]
    data --> exp3["Experiment 3: length vs hardness<br/>is hard just long?"]
    exp1 --> exp2["Experiment 2: DPO training<br/>fix, drop or control for length"]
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
| [auditdpo/selective-dpo-orderings](https://huggingface.co/datasets/auditdpo/selective-dpo-orderings) | `7a1fa93` | Experiments 1, 2 and 3 |
| [auditdpo/panel](https://huggingface.co/datasets/auditdpo/panel) | `48c8ae4` | Experiments 1 and 2 |
| [auditdpo/length-subsets](https://huggingface.co/datasets/auditdpo/length-subsets) | `552b529` | Experiments 2 and 3 |


## Runtime and compute

To recreate full experiments from scratch including API calls, GPU compute and to re-publish datasets, add the following secrets

| Step | Runs on | Secret | Time | Cost |
|---|---|---|---|---|
| Experiment 1: judge panel | [OpenRouter](https://openrouter.ai/) | API key in `/etc/secrets/open-router` | 3 h | $38.87 |
| Experiment 2: DPO training | GPU | TODO | TODO | TODO |
| Publishing the datasets | [huggingface.co/auditdpo](https://huggingface.co/auditdpo) | token in `/etc/secrets/hf` | | none |


## Project structure

<details open>
<summary>Folders</summary>

- [`audit_dpo/`](audit_dpo/): code and pins every experiment shares
- [`experiment_01_judge_panel/`](experiment_01_judge_panel/): Experiment 1
- [`experiment_02_label_swap/`](experiment_02_label_swap/): Experiment 2
- [`experiment_03_length_vs_hardness/`](experiment_03_length_vs_hardness/): Experiment 3
- [`tests/`](tests/): one test file per module
- [`docs/`](docs/): the study plan and the references
- `data/` and `runs/`: downloaded inputs and run outputs, git-ignored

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
