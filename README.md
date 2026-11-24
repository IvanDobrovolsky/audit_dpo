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
make data        # pinned datasets into data/ (1.4 GB), SHA-256 checked
make check       # lint and tests
make reproduce   # recompute every result; fail on any changed or new file in a results/ folder (needs make data)
make format
```

Code follows the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html), checked by ruff.

## Layout

| Path | Contents |
|---|---|
| `audit_dpo/` | Code and pins shared by the experiments: `constants.py` (dataset revisions and checksums, the seed, the pair counts), `ultrafeedback.py` (the pairs ranked by Selective DPO's learning order, each prompt's source), `sampling.py`, `hashing.py`, `provenance.py` and `fetch_data.py` (`make data`) |
| `experiment_01_judge_panel/` | Experiment 1 (judge panel): the Audit DPO judge panel, one script per step (`build_requests.py`, `send_requests.py`, `draw_audit.py`, `score_census.py`, `wording_check.py`, `score_audit.py`) and `config.py` |
| `experiment_02_label_swap/` | Experiment 2 (label-swap training): planned |
| `experiment_03_length_vs_hardness/` | Experiment 3 (length vs hardness) and the training subsets for Experiment 2 (`subsets.py`, `config.py`) |
| `tests/` | Unit tests |
| `docs/` | Plan, judge-panel protocol, `references.bib` |
| `data/`, `runs/` | Downloaded inputs and run outputs |
