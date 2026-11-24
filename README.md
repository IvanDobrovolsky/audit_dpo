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

This is the abstract of the pre-analysis plan submitted on 2026-11-04. The design is in [`docs/plan.md`](docs/plan.md).

## Getting started

Requires [uv](https://docs.astral.sh/uv/). Run everything from the repo root.

```bash
uv sync          # create .venv with the pinned packages from uv.lock
make data        # download the pinned public inputs into data/ (about 1.4 GB) and check their SHA-256
make check       # lint and unit tests (about 30 s)
make reproduce   # recompute Experiment 1 from its archived raw logs and compare with results/ (about 10 s, no API calls)
make length      # recount Experiment 3 from released files (about 10 s, no training, no API calls)
make subsets     # build Experiment 3's training subsets (about 15 s, no training, no API calls)
```

No step needs an API key or a GPU. Paid API calls and training never run from `make`. Of the download, 0.9 GB is the
six raw UltraFeedback files; `make length`, `make subsets` and the judge panel's `build` read them, to tell task
prompts from chat prompts (and, for the judge panel's report-only splits, to read UF's own aspect ratings).

The Audit DPO judge panel runs from `experiment_01_judge_panel/judge_panel.py` (see its
[README](experiment_01_judge_panel/README.md) and [`docs/protocol.md`](docs/protocol.md)). Its `build`, `score` and
audit steps cost $0; its `run` step spends money and needs the team's approval file. `score` of the census shows
results, so it waits until the authors have labelled their audit sheets blind (`--unblind`).

## Repository layout

| Path | Contents |
|---|---|
| `audit_dpo/` | Shared code: data frame, hash sampling, judge requests, the OpenRouter caller, agreement statistics, the author audit, length subsets. `audit_dpo/constants.yaml` pins every dataset revision, checksum, seed, prompt and judge |
| `experiment_01_judge_panel/` | Experiment 1 (judge panel): scripts, prompts, archived raw logs (`raw/`), results and [`report.md`](experiment_01_judge_panel/report.md). Also `judge_panel.py`, the Audit DPO judge panel (PAP §3.3) |
| `experiment_02_label_swap/` | Experiment 2 (label-swap training): planned, six arms; see [`docs/plan.md`](docs/plan.md) §5 |
| `experiment_03_length_vs_hardness/` | Experiment 3 (length vs hardness): length vs difficulty, counted from released files, and the training subsets for the length arms |
| `tests/` | Unit tests (`make test`) |
| `docs/` | [Plan](docs/plan.md), [judge-panel protocol](docs/protocol.md), one-page [research brief](docs/research-brief.md), references, AI-use log, [code guidelines](docs/code-guidelines.md) |
| `data/`, `runs/` | Downloaded inputs and run outputs; not tracked by git |

The paper's LaTeX source lives in Overleaf, not in this repo (`paper/` was removed on 2026-11-06).
