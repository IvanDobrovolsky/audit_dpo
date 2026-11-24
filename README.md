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
make reproduce   # recompute every result and compare with results/ (needs make data)
make format
```

## Layout

| Path | Contents |
|---|---|
| `audit_dpo/` | Shared code. `constants.yaml` pins every dataset revision, checksum, seed, prompt and judge |
| `experiment_01_judge_panel/` | Experiment 1 (judge panel), its `report.md`, and `judge_panel.py`, the Audit DPO judge panel |
| `experiment_02_label_swap/` | Experiment 2 (label-swap training): planned |
| `experiment_03_length_vs_hardness/` | Experiment 3 (length vs hardness) and the training subsets for Experiment 2 |
| `tests/` | Unit tests |
| `docs/` | Plan, judge-panel protocol, `references.bib` |
| `data/`, `runs/` | Downloaded inputs and run outputs |

## Conventions

**Environment**
- uv only, never `pip`. Add packages with `uv add` (`--dev` for tools) and commit `uv.lock` with `pyproject.toml`.
  Move `exclude-newer` forward only in its own commit.
- Training packages (PyTorch, TRL) go in a `train` dependency group, installed only on the GPU host with
  `uv sync --group train`.

**Code**
- Google Python Style Guide, enforced by ruff, with 120-character lines.
- One-line docstrings ("Return ...", "Build ..."). Add `Args:`, `Returns:` or `Raises:` only for what the name and
  type leave unclear. Never add a file to the docstring exemptions in `pyproject.toml`.
- Comments only for a non-obvious why. Never restate the code, tell history or cite documents.
- Type hints on every public function and no `typing.Any`. Use a precise type, a dataclass, a `TypedDict`, or
  `audit_dpo.hashspec.JSON` for parsed JSON or YAML of open shape.
- Code used by more than one experiment goes in `audit_dpo/`; code used by one stays in its folder. Never copy code
  between experiments.
- Each experiment folder holds a `README.md` (question, how to reproduce, status, findings), its scripts, `results/`
  and `raw/` (archived logs, never edited).

**Reproducibility**
- Every pin lives in `audit_dpo/constants.yaml`: dataset revisions and SHA-256 hashes, model and judge versions,
  tokenizers, seeds. Code never hard-codes one.
- Prefer hash-ranked sampling (`audit_dpo/sampling.py`) to random draws. Every random step takes its seed from a
  config, through one helper that seeds Python, NumPy and PyTorch. On GPU, set
  `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, then measure and report the
  nondeterminism that remains.
- Hash content, not files, with `audit_dpo/hashspec.py`: parquet bytes depend on the writer, gzip bytes on the
  compressor.
- Every run writes `runs/<run_id>/manifest.json`: git commit and dirty flag, config and seed, SHA-256 of each input and
  of `uv.lock`, hardware, start and end times, cost.
- Every number, table and figure in the paper comes from a script in its experiment folder, with a `--check` mode that
  recomputes it and fails on any difference. The experiment README says which script makes which figure.
- Paid steps (API calls, GPU time) need a hard spending cap, a ledger guard in the script, an explicit flag such as
  `--i-understand-this-spends-money`, the team's go-ahead, and every raw response logged. Never re-run an archived
  paid run.
- Secrets are read at run time from `/etc/secrets` or the environment. Never print, log, write or commit them.

**Tests**
- `make check` passes before every commit. New logic gets a unit test.
- Tests that need `data/` skip cleanly without it. The full suite stays under a minute.

**Writing**
- Plain, short sentences. Tables or lists to compare things. No filler or hype ("comprehensive", "robust",
  "leverage", "crucial", "it is worth noting") and no emojis.
- Every number has a source: a file, a script or a citation. Mark a claim **[verified]** when it was recomputed from
  data or read in the source, **[agent-reported]** otherwise.
- No metadiscourse: write about the subject, not about the document, the repo or its history.
- One name per thing: "Experiment 1 (judge panel)", "Experiment 2 (label-swap training)", "Experiment 3 (length vs
  hardness)", "Audit DPO judge panel".
- Quote papers verbatim from the full text, with the section or page. Say "novel" or "first" only after a literature
  check.

**Git**
- Small commits whose message says what changed and why.
- Never commit `data/`, `runs/`, `.venv/`, secrets, or notebook outputs that contain data. Notebooks are for
  exploration only; anything the paper uses moves into a script.
