# Code and writing guidelines

Rules for everything in this repo: code, configs, READMEs, docs and commit messages. `make check` enforces the code
style; the rest is on us. If a rule gets in the way, change this file in a commit that says why.

## 1. Environment

- **uv only.** `uv sync` creates `.venv/` from `uv.lock`. Never run `pip install`, and never install into the system
  Python.
- **Adding a package:**
  - `uv add <package>` for a runtime package; `uv add --dev <package>` for a tool.
  - Commit `pyproject.toml` and `uv.lock` together.
  - `[tool.uv] exclude-newer` freezes the resolution date. Move it forward on purpose, in its own commit.
- **Training packages** (PyTorch, TRL) go in a `train` dependency group and are installed only on the GPU host with
  `uv sync --group train`. Laptops never install them.
- **Run code** with `.venv/bin/python` or `uv run`, from the repo root. The Makefile does this for you.

## 2. Code style

- **The base is the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html).** Ruff enforces
  most of it: `make lint` checks, `make format` fixes. Configuration is in `pyproject.toml`. Our three deviations:
  - lines up to 120 characters;
  - single-letter math names (`L`, `A`, `N`) allowed inside functions;
  - `__init__` arguments documented in the class docstring.
- **Docstrings** follow Google style.
  - Every public module, class and function has one.
  - The first line is a one-sentence summary. Add `Args:`, `Returns:` and `Raises:` when they are not obvious from
    the signature.
  - Files written before these rules are listed in `pyproject.toml` under "Docstrings owed". Remove a file's line
    once it is documented. Never add a line.
- **Type hints** on every public function.
- **Names** say what a thing is: `reversal_rate`, not `rr`. Standard short names are fine: `df`, `n`, `k`, `p`, `i`.
- **Comments** explain why: an assumption, a unit, a reference to the protocol. They do not restate the code.
- **Where code lives:**
  - Code used by more than one experiment goes in `dpoaudit/`.
  - Code used by one experiment stays in that experiment's folder.
  - No copied code between experiments: move it to `dpoaudit/` instead.

## 3. Layout

- **`experiment_NN_name/`**, one folder per experiment, self-contained:
  - `README.md` with the question, the command to run, the status and the findings;
  - its scripts and configs;
  - `results/` for small outputs that git tracks;
  - `raw/` for archived logs that are never edited.
- **`data/`** holds downloaded inputs only. `make data` fetches them and checks each SHA-256 against
  `dpoaudit/constants.yaml`. Nothing in `data/` is made by hand. Git ignores it.
- **`runs/<run_id>/`** holds checkpoints and large outputs. Git ignores it.

## 4. Reproducibility

- **Pin everything** in `dpoaudit/constants.yaml`: dataset revisions and SHA-256 hashes, model and judge versions,
  tokenizers, seeds. Code reads pins from there and never hard-codes them.
- **Seeds.**
  - Every random step takes its seed from a config, through one helper that seeds Python, NumPy and PyTorch.
  - Prefer hash-ranked sampling, as `dpoaudit/sampling.py` does, over random draws.
  - On GPU, set `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
  - Measure what nondeterminism remains by re-running a short job, and report it.
- **Every run writes `runs/<run_id>/manifest.json`** containing:
  - the git commit and whether the tree was dirty;
  - the config and seed;
  - the SHA-256 of each input and of `uv.lock`;
  - the hardware;
  - start and end times;
  - the cost.
- **Every number, table and figure in the paper comes from a script** in its experiment folder. The experiment README
  says which script makes which figure.
- **Results the paper relies on have a check mode** (`--check`, as in `make reproduce`) that recomputes them and
  fails on any difference.
- **Paid steps** (API calls, GPU time) need all of the following:
  - a hard spending cap and a ledger guard in the script;
  - an explicit flag such as `--i-understand-this-spends-money`;
  - the team's go-ahead;
  - every raw response logged.

  Never re-run an archived paid run.
- **Secrets** are read at run time from `/etc/secrets` or the environment. They are never printed, logged, written
  to files or committed.

## 5. Tests

- **`make check`** (lint and tests) must pass before every commit.
- **New logic gets a unit test.** Tests that need downloaded data skip cleanly when it is absent.
- **The full suite stays under a minute.**

## 6. Writing

This applies to READMEs, docs, docstrings, comments, commit messages and the paper's notes.

- **Plain, short sentences.** Say what was done, what was found and how sure we are.
- **Every number has a source:** a file, a script or a citation.
  - Mark a claim **[verified]** when it was recomputed from data or read in the source.
  - Mark it **[agent-reported]** otherwise.
- **No filler or hype.**
  - Cut words such as "comprehensive", "robust", "leverage", "delve", "crucial", "seamless", "cutting-edge",
    "it is worth noting" and "in conclusion".
  - "Novel" and "first" only after a literature check.
  - No emojis and no rhetorical questions.
- **Use a table or a list when comparing things**, not a long paragraph.
- **Use one name for each thing:**
  - "Experiment 1 (judge panel)";
  - "Experiment 2 (label-swap training)";
  - "Experiment 3 (length vs hardness)";
  - "judge-panel calibration".

  Never "pilot".
- **Quote papers verbatim from the full text**, with the section or page.
- **Log AI-assisted text or code** in `docs/ai-use-log.md`.

## 7. Git

- **Small commits.** The message says what changed and why.
- **Never commit** `data/`, `runs/`, `.venv/`, secrets, or notebook outputs that contain data.
- **Notebooks are for exploration only.** Anything the paper uses moves into a script.
