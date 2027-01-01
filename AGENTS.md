# Guidelines for AI coding agents

"Are Hard Examples Hard or Mislabeled? An Analysis of Discarded Pairs in Direct Preference Optimization", a Stanford
CS329H project: paper and code due 2026-12-03, then an ICLR 2027 workshop (deadline about 2027-02-01).
`docs/overview.md`, the one study plan, gives the steps and their rules; read it first. Run `uv sync`, `make check` and `make reproduce` from the repo root.

## Layout

- `audit_dpo/`: one package. Its root holds the code and pins more than one step shares, `reproduce.py` and
  `pipeline.py`; one subpackage per step, in the order the data flows: `panel/` (the judge panel and the author audit),
  `length/` (length against difficulty and the training subsets), `train/` (the training sets, the bundle and the runs'
  MLflow dashboards; `train/gpu/` is the GPU host's code), `eval/` (judging and scoring the benchmark replies),
  `analysis/` (comparisons of the results) and `figures/` (the paper's figures, one script each, with their shared
  `style.py`, and `docs_tables.py`, which fills the result tables of `docs/overview.md`). A step imports only
  `audit_dpo/`'s root and earlier steps.
- `annotations/`: the authors' label files and `audit_draw.csv`. `results/`: every step's small final outputs, named
  `<step>_<what>`.
- `tests/`; `docs/overview.md` (our report, begun from the CS329H final report, then the study plan, notes and
  future work, with a `<!-- show: ... -->` line where a result goes), `docs/qwen3-0.6b-runs.md` (the keys and the
  runs left) and `docs/references.bib`. `notebooks/`: marimo notebooks; `report.py` (`make report`) shows what is
  out of date, then `docs/overview.md` with every result drawn from `results/`.
- `data/` (downloaded inputs) and `runs/` (training outputs) are git-ignored.

## Rules

- **Ask first** before anything that spends money, leaves the machine or is hard to undo: API runs, GPU jobs, cloud
  resources, installs, deleting files, pushing.
- **Paid runs** have no budget in code: the OpenRouter key's credit limit and the OpenAI organization's prepaid credit
  (with auto-recharge off) are the hard caps, set before the run. Every call attempt is logged: the panel's in
  `runs/panel/<judge>.jsonl`, the benchmark judges' in `runs/eval/<judge>/<run>.jsonl`. Keys come only from files, never
  environment variables: OpenRouter from `/etc/secrets/open-router` (the panel and the benchmark judges on OpenRouter),
  OpenAI from `/etc/secrets/openai` (the benchmark judges on OpenAI's own API), Hugging Face from `/etc/secrets/hf`
  (publishing only); `make data` and `make reproduce` need none. Never read, print or log a key.
- **Git:** commit or push only when a team member asks; never rewrite published history. No attribution trailers
  ("Co-Authored-By", "Generated with").
- **No training or model-weight downloads on a laptop:** only short CPU checks and API orchestration under `nice`.
  Check for leftover processes after a long task.
- **Human labels** come only from the authors' blinded 100-pair audit: no crowdworkers, no new dataset.
- **Record AI-assisted work** in the team's AI-use log (`data/ai-use-log.md`, not tracked); the course requires three
  AI disclosures with the submission.
- **Names:** the steps are panel, length, train, eval, analysis and figures, answering the study's Q1, Q2 and Q3; no
  experiment numbers.

## Academic integrity

The course allows AI tools for the project as long as the team takes responsibility for scientific standards. Agents
help with code, data, analysis and checking. The scientific work and the writing are the team's.

Agents must not:
- write manuscript text: no paragraphs, sections, abstract, captions, the three AI disclosures or replies to
  reviewers. They may give an outline of headings, tables of numbers with their sources, and comments on a team draft
  that point to a problem without rewriting it;
- fabricate or alter data, results, quotes or citations, or present a number, quote or reference they have not
  checked;
- change an analysis after seeing results to get a better number; the study plan in `docs/overview.md` is fixed
  before results, and any deviation is reported as one;
- drop or hide failed runs, errors or unfavourable results;
- present others' ideas or text without attribution;
- look at panel results before the authors' audit labels are in, or produce labels in the authors' place.

When a request crosses one of these lines, the agent declines and offers what it can do instead (structure, data,
checks, review).

## Code

- uv only: `uv add` (`--dev` for tools); commit `uv.lock` with `pyproject.toml`.
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) via ruff with 120-character lines.
  `make check` also enforces at most 500 lines per file and short, simple functions. The only import aliases are
  `import numpy as np` and `import pandas as pd`; never alias the repo's own modules.
- Flat scripts, one job each, named for the job, run as modules, each with a `make <step>-<script>` target (`make
  panel-judge`, `make eval-score`); the figures share one `make figures`; `make pipeline` runs a model's scripts from
  `make data` to the figures as a Metaflow flow (`audit_dpo/pipeline.py`), each step skipping the work done and checking
  what it made: the GPU host's run with `HOST=`, the judge calls with `PAY=True`, then the scores, analyses and figures,
  `eval-publish` with `PUBLISH=True` and the model's dashboards (`make train-dashboard`; with `HOST=` also after each
  5-minute copy of the host's outputs); it ends with `make eval-state`, which reads each model's state from `runs/`
  and the pins and logs the one command that does its next step. The panel, length and their publish scripts run on
  their own. Settings live in the step's `config.py`; a script may take a command-line argument that picks one of the
  configurations defined there (the GPU's training: `python run_all.py qwen3-1.7b`).
- Simple and robust: checks only at real boundaries that protect data or money, few branches, few constants (inline a
  value used once and never tuned). Every `main()` reads as a short list of well-named steps. Every file starts with
  one line that says plainly what it does.
- Code and pins used by more than one step, and the API clients (`openrouter.py`, `openai_api.py`), live in
  `audit_dpo/`'s root; code for one step stays in its folder. Never copy code between steps.
- Shared settings live in `audit_dpo/config.py`, a step's own in its `config.py`; a module needing both imports
  `audit_dpo.config` by full name, and another step's config the same way (`audit_dpo.train.config`).
- Inputs are fixed by pinned revisions in `audit_dpo.config.INPUTS`, and files of other projects' GitHub repositories or
  Hugging Face Spaces by the commit in their URL in `audit_dpo.config.RAW_INPUTS`, and whole published dataset revisions
  (the benchmark replies, judge calls and per-pair losses) in `audit_dpo.config.REVISIONS`. The pipeline writes the
  eval revision and each model's DPO checkpoints in `audit_dpo/train/gpu/pins.json` (`audit_dpo/pins.py`), after a
  publish and a GPU run, never by hand. Published data lives on huggingface.co/auditdpo at pinned revisions;
  `audit_dpo/huggingface.py` downloads and uploads it (stopping on a file that holds an API key, the OpenRouter
  account's user id or an OpenAI organization or project id), and `make data` pulls it.
- Output goes through `logging`: `logger = logging.getLogger(__name__)` with `%s` arguments, and each script calls
  `audit_dpo.log.setup()` at its entry point. Ruff bans `print`.
- One-line docstrings; comments only for a non-obvious why. Type hints everywhere, no `typing.Any`
  (`pydantic.JsonValue` for open JSON). Pins, judges, OpenRouter and OpenAI replies, logged attempts and HelpSteer3
  lines are pydantic models; tables stay in pandas.
- Judge answers are one table, `panel.parquet`, pinned in `INPUTS["panel"]` (`make data`). `panel/judge.py`
  appends one JSON line per call attempt to `runs/panel/<judge>.jsonl`; `judge.read_answers` reads the
  table and those lines, and `panel/publish.py` publishes both as a new revision to pin, with the panel's per-pair
  tables (`pairs.parquet`, `audit.parquet`). A rerun sends only the jobs not done.
- Small final outputs are CSV or JSON in `results/`, named `<step>_<what>` and written directly by the script that
  computes them (`json.dumps(obj, indent=1, ensure_ascii=False) + "\n"` or `DataFrame.to_csv(index=False,
  lineterminator="\n")`); there is no results module. Figures are PDFs, `figure_<what>.pdf` (the overview and the
  engineering system design also SVGs, which the README shows), written by `figures/<what>.py` with no creation date, so
  they compare byte for byte too. `make reproduce` runs `make data`, then `audit_dpo/reproduce.py` recomputes them,
  the audit files and the published tables in memory, and fails if any differs from its file or a file in `results/`
  has no script. The score step's tables and the comparison's and the agreement's bootstraps keep their results in
  `runs/cache/` (`audit_dpo/cache.py`), keyed by their inputs, their code, the packages and the platform, so a rerun
  reads them back; with `runs/cache/` deleted, everything is computed again.
- Figures, the result tables in `docs/overview.md` (between `<!-- results: ... -->` markers, filled by `make figures`
  and checked by `make reproduce`) and notebooks that show the study's results take them only from `results/` files and
  never hardcode one (the report also reads each model's state from `runs/` and the pins, and recomputes the results
  files, as `make reproduce` does, to flag the stale ones). They take judges, methods and sizes from the data, and their
  display names from `audit_dpo/config.py` (methods, sizes) and the eval and panel configs (judges).
- Sample by hash rank (`audit_dpo/sampling.py`; elsewhere only the GPU host's code hashes, for its reference cache
  and 2-fold split). Only the bootstrap and the blinded label-file ids and orders use a random generator, apart from
  AlpacaEval's own seeded rules, ported unchanged in `audit_dpo/eval/alpaca_eval.py`. On GPU, turn on deterministic
  algorithms and measure what nondeterminism remains.
- New logic gets a test. Tests block the network, skip cleanly without `data/`, and the suite stays under a minute.

## Writing and evidence

- Plain, short sentences; tables or lists to compare things; no filler. No text about the document itself, its edit
  history, or how long or how cheap a step is.
- Every number has a source. Label claims **[verified]** (recomputed, or read in the source) or **[agent-reported]**.
- Quote papers verbatim from the full text (`arxiv.org/html/<id>`), not from summaries. Answer questions about
  another paper from its own paper and repository.
- Before calling anything new, search adjacent fields too: noisy-label learning, data pruning, psychometrics,
  crowdsourcing.
- Brainstorm each step's rules and review them adversarially before the step runs; record them in `docs/overview.md`.
