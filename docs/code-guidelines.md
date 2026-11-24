# Code and writing guidelines

Rules for the code, configs, READMEs, docs and commit messages in this repo. `make check` enforces the code style;
the rest is on us. To change a rule, edit this file in a commit that says why.

## 1. Environment

- **uv only.** `uv sync` builds `.venv/` from `uv.lock`. Never run `pip install` or install into the system Python.
- **Adding a package:** `uv add <package>` for runtime code, `uv add --dev <package>` for a tool. Commit
  `pyproject.toml` and `uv.lock` together. `[tool.uv] exclude-newer` freezes the resolution date; move it forward on
  purpose, in its own commit.
- **Training packages** (PyTorch, TRL) go in a `train` dependency group, installed only on the GPU host with
  `uv sync --group train`.
- **Run code** from the repo root with `.venv/bin/python` or `uv run`. The Makefile does this for you.

## 2. Code style

- **Base: the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html).** Ruff enforces most of
  it (`make lint` checks, `make format` fixes, settings in `pyproject.toml`). Our deviations:
  - lines up to 120 characters;
  - single-letter math names (`L`, `A`, `N`) inside functions;
  - `__init__` arguments documented in the class docstring.
- **Module docstring:** one line saying what the module is. A script may add a usage line. No rule lists, history,
  dates, or references to reviews, decisions or other documents.
- **Function and class docstrings:** a one-line summary ("Return ...", "Build ...", "Load ..."). Add `Args:`,
  `Returns:` or `Raises:` only for what the name and type leave unclear, one short line each, without restating
  types. Ruff requires an `Args:` section to list every argument, so when only one is unclear, say it in the summary
  instead. Every public module, class and function has a docstring; a private helper (`_name`) whose behaviour is
  obvious may have none. Files exempt from docstring checks are listed in `pyproject.toml`; never add one.
- **Comments** explain a non-obvious why, such as why a hash purpose string must never change. Do not restate the
  code, narrate, cite documents or tell project history.
- **Type hints** on every public function, and **no `typing.Any`** (`make lint` fails on it). Use the precise type:
  a concrete type, a dataclass or `TypedDict` for a record with known keys, a `collections.abc` protocol, or
  `audit_dpo.hashspec.JSON` for parsed JSON or YAML whose shape is open. Use `object` only for a value passed through
  untouched.
- **Error messages and `--help` text** are short: what went wrong, or what the option does.
- **Names** say what a thing is: `reversal_rate`, not `rr`. Standard short names are fine: `df`, `n`, `k`, `p`, `i`.
- **Where code lives:** code used by more than one experiment goes in `audit_dpo/`; code used by one experiment stays
  in its folder. Never copy code between experiments; move it to `audit_dpo/` instead.

## 3. Layout

- **`experiment_NN_name/`**: one self-contained folder per experiment, with
  - `README.md`: the question, the command to run, the status and the findings;
  - its scripts and configs;
  - `results/`: small outputs that git tracks;
  - `raw/`: archived logs, never edited.
- **`data/`** holds downloaded inputs only. `make data` fetches them and checks each SHA-256 against
  `audit_dpo/constants.yaml`. Nothing in it is made by hand. Git ignores it.
- **`runs/<run_id>/`** holds checkpoints and large outputs. Git ignores it.

## 4. Reproducibility

- **Pin everything** in `audit_dpo/constants.yaml`: dataset revisions and SHA-256 hashes, model and judge versions,
  tokenizers, seeds. Code reads pins from there and never hard-codes them.
- **Seeds.** Every random step takes its seed from a config, through one helper that seeds Python, NumPy and PyTorch.
  Prefer hash-ranked sampling (`audit_dpo/sampling.py`) to random draws. On GPU, set
  `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Measure the nondeterminism that
  remains by re-running a short job, and report it.
- **Hash content, not files**, with `audit_dpo/hashspec.py`: parquet bytes depend on the writer library, and gzip
  bytes on the compressor.
- **Every run writes `runs/<run_id>/manifest.json`** with the git commit and whether the tree was dirty, the config
  and seed, the SHA-256 of each input and of `uv.lock`, the hardware, the start and end times, and the cost.
- **Every number, table and figure in the paper comes from a script** in its experiment folder. The experiment README
  says which script makes which figure.
- **Results the paper relies on have a check mode** (`--check`, as in `make reproduce`) that recomputes them and
  fails on any difference.
- **Paid steps** (API calls, GPU time) need a hard spending cap and a ledger guard in the script, an explicit flag
  such as `--i-understand-this-spends-money`, the team's go-ahead, and every raw response logged. Never re-run an
  archived paid run.
- **Secrets** are read at run time from `/etc/secrets` or the environment. Never print, log, write or commit them.

## 5. Tests

- **`make check`** (lint and tests) passes before every commit.
- **New logic gets a unit test.** Tests that need downloaded data skip cleanly when it is absent.
- **The full suite stays under a minute.**

## 6. Writing

For READMEs, docs, docstrings, comments, commit messages and the paper's notes.

- **Plain, short sentences.** Say what was done, what was found and how sure we are.
- **Every number has a source:** a file, a script or a citation. Mark a claim **[verified]** when it was recomputed
  from data or read in the source, **[agent-reported]** otherwise.
- **No filler or hype.** Cut words such as "comprehensive", "robust", "leverage", "delve", "crucial", "seamless",
  "cutting-edge", "it is worth noting" and "in conclusion". "Novel" and "first" only after a literature check. No
  emojis and no rhetorical questions.
- **Use a table or a list when comparing things**, not a long paragraph.
- **One name for each thing:** "Experiment 1 (judge panel)", "Experiment 2 (label-swap training)", "Experiment 3
  (length vs hardness)", "Audit DPO judge panel". Never "pilot".
- **Quote papers verbatim from the full text**, with the section or page.
- **Log AI-assisted text or code** in `docs/ai-use-log.md`.

## 7. Git

- **Small commits.** The message says what changed and why.
- **Never commit** `data/`, `runs/`, `.venv/`, secrets, or notebook outputs that contain data.
- **Notebooks are for exploration only.** Anything the paper uses moves into a script.
