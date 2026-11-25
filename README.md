# Are Hard Examples Hard or Mislabeled? An Analysis of Discarded Pairs in Direct Preference Optimization

## Abstract

Data selection methods for Direct Preference Optimization (DPO) often drop a large amount of costly and scarce
preference data. For example, Selective DPO removes the 50% of preference pairs that a model finds hardest to learn,
reporting increased performance. However, a high DPO loss can also indicate examples with incorrectly flipped labels,
or simply reflect sequence-length bias. We present Audit DPO, which identifies mislabeled preference data using an AI
jury. Furthermore, we decouple difficulty from verbosity using two length-controlled baselines: Len-50 (random
sampling matching Selective DPO’s length distribution) and Easy-Len-50 (Selective DPO difficulty filtering within each
length decile). We train on a Qwen3 model ladder (0.6B–1.7B) and evaluate on AlpacaEval 2.0, Arena-Hard-Auto, and
MT-Bench. Our results demonstrate when it is beneficial to relabel hard pairs rather than discarding them, and
investigate if Selective DPO’s gains are indeed from length bias.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
make data        # pinned public datasets and the team's published data (huggingface.co/auditdpo) into data/ (1.4 GB)
make check       # lint and tests
make reproduce   # recompute every result and compare it with results/ (needs make data)
make rater       # the author audit's labelling page at http://127.0.0.1:8329 (after the audit is drawn)
make format
```

Code follows the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html), checked by ruff;
`make check` also keeps every Python file at 500 lines or fewer.

## Keys

Secrets are read at run time and never printed or logged.

| Step | Secret | Set in |
|---|---|---|
| Experiment 1 `panel` and `wording` (paid) | OpenRouter key: `OPENROUTER_API_KEY`, else `/etc/secrets/open-router` | `experiment_01_judge_panel/config.py` |
| Publishing data to huggingface.co/auditdpo | Hugging Face token: `/etc/secrets/hf` | `audit_dpo/config.py` |
| `make data`, `make check`, `make reproduce` | none | |

`make data` only downloads the pinned public data. `make reproduce` only recomputes the numbers from that data and the
judges' answers it includes and the tracked labels, and sends nothing.

## Layout

| Path | Contents |
|---|---|
| `audit_dpo/` | Code and pins shared by the experiments: pinned inputs, the seed and pair counts, the ranked UltraFeedback pairs, sampling, Hugging Face download and upload |
| `experiment_01_judge_panel/` | Experiment 1 (judge panel), with its tracked labels and results; the judges' answers are on huggingface.co/datasets/auditdpo/panel-answers |
| `experiment_02_label_swap/` | Experiment 2 (label-swap training): planned |
| `experiment_03_length_vs_hardness/` | Experiment 3 (length vs hardness) and the training subsets for Experiment 2 |
| `tests/` | Unit tests |
| `docs/` | The study plan (`plan.md`) and `references.bib` |
| `data/`, `runs/` | Downloaded inputs and training outputs, git-ignored |
