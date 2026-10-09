# Are Hard Examples Hard or Mislabeled? A Label-Swap Test of Discarded Pairs in Direct Preference Optimization

Ivan Dobrovolskyi and collaborators (TBD) · Stanford CS329H, Autumn 2026 · paper plan due 2026-11-04, paper and code
2026-12-03, ICLR 2027 workshop around 2027-02-01

## Abstract

As submitted for the CS329H imagined abstract on 2026-10-04. The bracketed sentence is the expected result of the
training experiment, which has not run yet; every other number comes from Experiment 1.

> Preference data is the training signal for aligned LLMs, yet methods that select this data rarely ask whether the
> pairs they discard are mislabeled. Data selection methods for Direct Preference Optimization (DPO) often drop the
> pairs a model finds hardest to learn, on the view that these pairs are too difficult to help. We examine the
> UltraFeedback pairs that Selective DPO discards as too hard. In an initial pilot, a panel of three LLM judges from
> different model families, each asked in both presentation orders, unanimously reversed GPT-4's label on 25% of
> these pairs (95% CI 19–31%), compared with 0% of the easiest pairs. Four further models, including GPT-4.1,
> confirmed most of these reversals (84%), and verdicts were stable on re-asking. Most reversals favored the longer
> response (82%), although the same judges did not prefer longer answers on benchmark pairs with known answers. We
> then hold the hard pairs fixed and change only their labels, flipping the pairs the panel reverses, and compare
> this with flipping the same number of pairs at random or by response length. [Training small Qwen3 models with DPO
> on each version, we expect correcting these labels to close most of the gap in length-controlled win rate between
> models trained on hard and on easy pairs, while random flips do not.] If so, much of the reported harm of hard
> pairs comes from label errors rather than difficulty, and we should check hard pairs before discarding them.

## What is here

Everything is in one folder, [`experiment-1-judge-panel/`](experiment-1-judge-panel/): the first experiment (the
three-judge panel run on 2026-10-04 and its cross-check by four other models), its archived raw logs, the code, and
the findings so far, including the literature review by Claude agents, Gemini Deep Research and Elicit.

```
experiment-1-judge-panel/
├── report.md        start here: what was run, the results, deviations, how to reproduce
├── results/         summaries and metrics of the panel and the cross-check
├── raw/             gzipped raw logs: every judge call, the spend ledger, the drawn sample
├── docs/            research-brief.md   the question, the gap, the findings, what is open
│                    plan.md             next steps (judge-panel calibration, Experiment 2), budget, open decisions
│                    related-work.md     closest work and every reference, one line each (BibTeX: references.bib)
│                    protocol.md         the judge-panel calibration protocol (draft)
│                    providers.md        model and provider per role, spending limits, key handling
│                    examples.md         real example pairs and a rendered judge prompt
│                    course-connections.md   the CS329H textbook sections and lectures the paper builds on
│                    ai-use-log.md       record of AI tool use, for the course disclosure
├── code/            the runners and analysis scripts, the dpoaudit library, tests, prompts, constants.yaml
├── Makefile         check, reproduce, dryrun, ledger (all $0 and offline)
└── pyproject.toml, uv.lock
```

## How to start

Requires [uv](https://docs.astral.sh/uv/). The environment is CPython 3.12, locked in `uv.lock`, with tokenizers
only: no torch and no model weights.

```bash
git clone <repo-url> dpo-margin-audit
cd dpo-margin-audit/experiment-1-judge-panel
uv sync
make check        # 161 unit tests in a few seconds; the data checks are skipped until data/ exists
```

### Get the data

`data/` is git-ignored. Every input is pinned to a revision and checked by SHA-256 (pins in `code/constants.yaml`).
From `experiment-1-judge-panel/`, this fetches what Experiment 1 and the tests need (public files, no key):

```bash
nice uv run python - <<'EOF'
from huggingface_hub import hf_hub_download
pins = [
    ("HuggingFaceH4/ultrafeedback_binarized", "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85", "data/train_prefs-00000-of-00001.parquet"),
    ("allenai/reward-bench-2", "7ff08853b0d5686e79b13fda8677024f566a104a", "data/test-00000-of-00001.parquet"),
    ("nvidia/HelpSteer3", "f6d145777bcbde96137596340fab89793acd1031", "preference/train.jsonl.gz"),
]
for repo, rev, filename in pins:
    hf_hub_download(repo, filename, repo_type="dataset", revision=rev, local_dir=f"data/hf/datasets/{repo}/{rev}")
EOF
C=52653aa7528cd04c9a5e1fa5fc06c5077c230a3f
F=selective-dpo/curricula/qwen-2.5-7b_ultrafeedback_binarized_learning_order.csv
mkdir -p "data/github/glorgao/SelectiveDPO/$C/$(dirname $F)"
curl -fL -o "data/github/glorgao/SelectiveDPO/$C/$F" "https://raw.githubusercontent.com/glorgao/SelectiveDPO/$C/$F"
cp "data/github/glorgao/SelectiveDPO/$C/$F" data/gao_qwen-2.5-7b.csv
shasum -a 256 data/gao_qwen-2.5-7b.csv    # expect dff256d2eeffb75dffb6ed99e6a66face32fdad4a9a2cd7cd05b7acdafe5ea13
```

### Reproduce Experiment 1

```bash
make reproduce    # recomputes every number from raw/ and compares it with results/; no API calls, seconds of CPU
```

It exits with status 1 on any difference. Then read [`report.md`](experiment-1-judge-panel/report.md) and
[`docs/research-brief.md`](experiment-1-judge-panel/docs/research-brief.md).

## Working rules

- **Paid API calls and GPU jobs** need the team's agreement and a hard spending cap first. Do not re-run
  `code/run_panel.py` or `code/run_crosscheck.py`: they make paid calls and refuse to start without an explicit flag.
- **API keys** come from environment variables, are never written to a file in the repository, and are never
  printed or logged. Never commit `data/`, `runs/`, keys or `.env` files (all git-ignored).
- **Scope:** public data, reward-model labels and LLM-judge labels only; no new human annotation.
- **Wording:** say "panel-reversed", not "mislabeled", until the human near-tie check has passed.
- **AI use:** the course requires disclosure, so record AI help in
  [`docs/ai-use-log.md`](experiment-1-judge-panel/docs/ai-use-log.md). The paper text is written by the authors.

No licence has been chosen yet, so keep the repository private. Datasets keep their own licences and are not
redistributed here.
