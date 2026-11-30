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

## Questions

- **Q1:** How many of the dropped pairs are mislabeled, how many are contested between different preferences, and how
  many are actually hard?
- **Q2:** Does fixing the mislabeled pairs give a better model than dropping them (Selective DPO) or keeping them (DPO)?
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
make reproduce
```

`make reproduce` downloads the pinned inputs, recomputes every file in `results/` and the published tables and
compares each byte for byte, and checks the audit draw and the label files in `annotations/` (without their labels).
It needs no API key or GPU: the paid and GPU steps' outputs are published on
[huggingface.co/auditdpo](https://huggingface.co/auditdpo) and pinned.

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
| [Qwen/Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | `da87bfb` | train/gpu |
| [Qwen/Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) | `ea980cb` | train/gpu |
| [lmarena-ai/arena-hard-auto-v0.1](https://huggingface.co/datasets/lmarena-ai/arena-hard-auto-v0.1) | `2a69efe` | train/gpu, eval |
| [tatsu-lab/alpaca_eval](https://huggingface.co/datasets/tatsu-lab/alpaca_eval) (CC BY-NC 4.0) | `2edc6fa` | train/gpu, eval |
| [github.com/tatsu-lab/alpaca_eval](https://github.com/tatsu-lab/alpaca_eval) (Apache-2.0) | `cd543a1` | eval |
| [github.com/lm-sys/FastChat](https://github.com/lm-sys/FastChat) (Apache-2.0) | `587d5cf` | train/gpu, eval |
| [github.com/lmarena/arena-hard-auto](https://github.com/lmarena/arena-hard-auto) (Apache-2.0) | `3071ef9` | eval |
| [lmsys/mt-bench](https://huggingface.co/spaces/lmsys/mt-bench) Space (licence "other") | `a4b674c` | eval tests |

## Runtime and compute

To rerun the paid and GPU steps and republish the datasets, add these secrets.

| Step | Runs on | Secret | Time | Cost |
|---|---|---|---|---|
| panel: judge panel | [OpenRouter](https://openrouter.ai/) | API key in `/etc/secrets/open-router` | 3 h | $38.87 |
| eval: benchmark judges (AlpacaEval 2.0, MT-Bench; the 1.7B models) | [OpenRouter](https://openrouter.ai/) | API key in `/etc/secrets/open-router` | TBD | $24.44 |
| train/gpu: SFT + 6 DPO methods + 2-fold hardness | GCP `g2-standard-4` (1× NVIDIA L4 24 GB) | W&B API key (`wandb login` / `~/.netrc` or `WANDB_API_KEY`) for live tracking | ~5–7 h | ~$3.50–$5.00 |
| train/gpu: quickstart smoke test (`smoke_test.py`) | CPU or 1× GPU (16 pairs) | none | ~2 min | <$0.05 |
| Publishing datasets and checkpoints | [huggingface.co/auditdpo](https://huggingface.co/auditdpo) | token in `/etc/secrets/hf` | ~2 min | none |

## Running the GPU and paid steps

- **Labels:** `make panel-rater` opens the labelling page on http://127.0.0.1:8329; each author's file is in
  [`annotations/`](annotations/).
- **GPU:** `make train-bundle` packs [`audit_dpo/train/gpu/`](audit_dpo/train/gpu/) (no imports from the rest of the
  repository; its [README](audit_dpo/train/gpu/README.md) lists the files) into `runs/exp2/training_bundle.tar`. On the
  host: `tar -xf training_bundle.tar`, `pip install -r requirements.txt` in a venv, then `python run_all.py qwen3-1.7b`
  inside tmux, or `./run_and_stop_vast.sh qwen3-1.7b` on Vast.ai. Pull the outputs back without weights:
  `rsync -avz --exclude='*.safetensors' gpu:~/training_bundle/out/ runs/exp2/`.
- **Judges:** GPT-4o (main numbers) and DeepSeek V3.1 judge through OpenRouter, one pinned zero-data-retention
  endpoint each. Set the key's credit limit first; it is the hard cap. A rerun sends only the calls not done.

## Notes

- 70 of the 60,679 training pairs have an empty answer in UltraFeedback itself (9 chosen, 61 rejected); they are kept.
- DPO's policy and reference keep fp32 weights with bf16 compute: in bf16 an update of 5e-6 (more than the DPO learning
  rate of 8e-7) cannot change 96.7% of Qwen3-1.7B-Base's weight-matrix entries, and one of 2e-5 cannot change 87.0%
  [verified: |w| · 2⁻⁸ > update, counted over the pinned weights on 2026-11-28].
- Task prompts are the ones from FLAN and FalseQA, and every other prompt counts as chat. A tie is a pair where GPT-4
  gave both answers the same score.

## Future work

- More random seeds: the PAP plans three per model; we ran one (seed 42).
- Hyperparameter tuning: every method uses Selective DPO's recipe for Qwen2.5-7B (β 0.01, learning rate 8e-7,
  batch 128), with no search for Qwen3.
- Arena-Hard-Auto: its generation, judging and scoring code is in the repository and tested, but not run.
- Larger models, beyond Qwen3 0.6B and 1.7B.

## Project structure

```text
audit_dpo/      one package: shared code and pins at the root, reproduce.py, one subpackage per step
annotations/    the authors' audit labels and the audit draw
results/        every step's results, named <step>_<what>
tests/          one test file per module
docs/           the study plan and the references
```

`data/` (downloaded inputs) and `runs/` (run outputs) are created locally and git-ignored.

## Styleguide and tests

[Google Python Style Guide](https://google.github.io/styleguide/pyguide.html), checked by
[ruff](https://docs.astral.sh/ruff/). `make check` lints, checks the formatting and runs the tests; `make format`
reformats and applies the linting fixes.
