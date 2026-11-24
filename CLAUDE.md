# Guidelines for AI coding agents

"Are Hard Examples Hard or Mislabeled? An Analysis of Discarded Pairs in Direct Preference Optimization", a Stanford
CS329H project: paper and code due 2026-12-03, then an ICLR 2027 workshop (deadline about 2027-02-01). The submitted
pre-analysis plan (PAP) is the design. `docs/plan.md` follows it, and `docs/protocol.md` makes the judge panel
concrete. Read `docs/plan.md` first. Run `uv sync`, `make check` and `make reproduce` from the repo root.

## Rules

- **The PAP decides the design.** Add nothing beyond it (stages, gates, extra training runs) without a stated reason
  and the team's go-ahead.
- **Ask first** before anything that spends money, leaves the machine or is hard to undo: API runs, GPU jobs, cloud
  resources, installs, deleting files, pushing.
- **Paid runs** need a hard cap, the ledger and an approval file from the team; every raw response is logged. Never
  print or log API keys.
- **Git:** commit or push only when a team member asks; never rewrite published history. No attribution trailers
  ("Co-Authored-By", "Generated with").
- **No training or model-weight downloads on a laptop:** only short CPU checks and API orchestration under `nice`.
  Check for leftover processes after a long task.
- **Human labels** come only from the authors' blinded 100-pair audit: no crowdworkers, no new dataset.
- **Record AI-assisted work** in the team's AI-use log (`data/ai-use-log.md`, not tracked); the course requires three
  AI disclosures with the submission.
- **Names:** "Experiment 1 (judge panel)", "Experiment 2 (label-swap training)", "Experiment 3 (length vs hardness)".
  Never "pilot".

## Academic integrity

The course allows AI tools for the project as long as the team takes responsibility for scientific standards. Agents
help with code, data, analysis and checking. The scientific work and the writing are the team's.

Agents must not:
- write manuscript text: no paragraphs, sections, abstract, captions, the three AI disclosures or replies to
  reviewers. They may give an outline of headings, tables of numbers with their sources, and comments on a team draft
  that point to a problem without rewriting it;
- fabricate or alter data, results, quotes or citations, or present a number, quote or reference they have not
  checked;
- change an analysis after seeing results to get a better number; the protocol is fixed before results, and any
  deviation is reported as one;
- drop or hide failed runs, errors or unfavourable results;
- present others' ideas or text without attribution;
- look at census results before the authors' audit labels are in, or produce labels in the authors' place.

When a request crosses one of these lines, the agent declines and offers what it can do instead (structure, data,
checks, review).

## Code

- uv only: `uv add` (`--dev` for tools); commit `uv.lock` with `pyproject.toml`. Training packages go in a `train`
  group, installed only on the GPU host.
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) via ruff with 120-character lines.
  `make check` also enforces at most 300 lines per file and short, simple functions.
- Flat scripts, one job each, named for the job. No command-line flags: run ids and settings live in the experiment's
  `config.py`, and a go-ahead is a file (an approval, a label sheet).
- Code and pins used by more than one experiment live in `audit_dpo/` (`constants.py`); code for one experiment stays
  in its folder. Never copy code between experiments.
- One-line docstrings; comments only for a non-obvious why. Type hints everywhere, no `typing.Any`
  (`audit_dpo.hashing.JSON` for open JSON).
- Run logs are append-only JSON lines in `runs/<run_id>/`. Small final outputs are CSV or JSON in the experiment's
  `results/`; `make reproduce` reruns the scripts and fails on any change there.
- Sample by hash rank, not a random generator. On GPU, turn on deterministic algorithms and measure what
  nondeterminism remains.
- New logic gets a test. Tests block the network, skip cleanly without `data/`, and the suite stays under a minute.

## Writing and evidence

- Plain, short sentences; tables or lists to compare things; no filler. No text about the document itself, its edit
  history, or how long or how cheap a step is.
- Every number has a source. Label claims **[verified]** (recomputed, or read in the source) or **[agent-reported]**.
- Quote papers verbatim from the full text (`arxiv.org/html/<id>`), not from summaries. Answer questions about
  another paper from its own paper and repository.
- Before calling anything new, search adjacent fields too: noisy-label learning, data pruning, psychometrics,
  crowdsourcing.
- Brainstorm a protocol and review it adversarially before it runs.
