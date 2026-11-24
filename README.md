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
make format
```

Code follows the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html), checked by ruff;
`make check` also keeps every Python file at 500 lines or fewer.

## Layout

| Path | Contents |
|---|---|
| `audit_dpo/` | Code and pins shared by the experiments: `config.py` (pinned dataset revisions, the seed, the pair counts), `ultrafeedback.py` (the pairs ranked by Selective DPO's learning order, each prompt's source), `sampling.py`, `huggingface.py` (download every pinned input for `make data`, and publish datasets) and `results.py` (write results files and compare them with the saved copies) |
| `experiment_01_judge_panel/` | Experiment 1 (judge panel): the Audit DPO judge panel, one script per step (`panel.py`, `audit.py`, `score.py`, `wording.py`), the OpenRouter client (`openrouter.py`), the statistics (`reliability.py`, `active_ppi.py`), `reproduce.py` (`make reproduce`) and `config.py` |
| `experiment_02_label_swap/` | Experiment 2 (label-swap training): planned |
| `experiment_03_length_vs_hardness/` | Experiment 3 (length vs hardness) and the training subsets for Experiment 2 (`subsets.py`, `build_subsets.py`, `config.py`); `reproduce.py` (`make reproduce`); `publish_subsets.py` publishes the table to huggingface.co/datasets/auditdpo/length-subsets |
| `tests/` | Unit tests |
| `docs/` | Plan, judge-panel protocol, `references.bib` |
| `data/`, `runs/` | Downloaded inputs and run outputs |
