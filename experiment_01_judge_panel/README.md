# Experiment 1: judge panel

Three LLM judges label every pair Selective DPO drops (H50) and the easiest pairs (E20); the three authors label a
blinded sample of 100 to check them. The rules are Steps 1 to 5 of [`docs/plan.md`](../docs/plan.md).

```mermaid
flowchart TD
    load["Load UltraFeedback and Selective DPO's order"] --> split["Split: H50 (hardest half), E20 (easiest 20%)"]
    split --> panel["Judge panel: 3 judges × 2 orders"]
    panel --> answers[("Panel answers")]
    answers --> draw["Draw audit: flip check + active sample"]
    draw --> labels["Author labels"]
    labels --> score["Score: Q1, flip list, agreement"]
    score --> ppi["Active PPI: share of H50 the authors reverse"]
    ppi --> wording["Wording check"]

    classDef step fill:#F4F1EB,stroke:#8C1515,color:#2E2D29
    classDef paid fill:#F4F1EB,stroke:#E04E39,stroke-width:3px,color:#2E2D29
    classDef human fill:#8C1515,stroke:#8C1515,color:#FFFFFF
    classDef estimate fill:#4298B5,stroke:#2E2D29,color:#FFFFFF
    class load,split,answers,draw,score step
    class panel,wording paid
    class labels human
    class ppi estimate
    linkStyle default stroke:#B1040E
```

## Run

From the repo root, after `make data`. The two paid steps need the OpenRouter key (see Keys in the root README) and
continue where they stopped when run again.

```bash
nice .venv/bin/python -B -m experiment_01_judge_panel.panel     # paid: run again until every job is done
nice .venv/bin/python -B -m experiment_01_judge_panel.publish   # then pin the revision it prints
nice .venv/bin/python -B -m experiment_01_judge_panel.audit     # draws the 100 pairs into labels/
make rater                                                      # each author labels the pairs in the browser
nice .venv/bin/python -B -m experiment_01_judge_panel.score     # writes results/ once every label is in
nice .venv/bin/python -B -m experiment_01_judge_panel.wording   # paid: run again until every job is done
```

## Panel run

Run on 2026-11-25, 00:49 to 03:49 UTC. Every answer is one table on Hugging Face,
[auditdpo/panel](https://huggingface.co/datasets/auditdpo/panel) (`panel.parquet`), pinned in `audit_dpo/config.py`.
Paid runs log new answers in `runs/panel/`; `publish.py` adds them to the table as a new revision.

| Judge | Model | Jobs | ok | rejected | not A or B | Cost (USD) |
|---|---|---|---|---|---|---|
| claude | anthropic/claude-haiku-5.5 | 84,948 | 84,948 | 0 | 63 | 9.82 |
| gemini | google/gemini-3.1-flash-lite | 84,948 | 84,944 | 4 | 408 | 16.36 |
| llama | meta-llama/llama-3.3-70b-instruct | 84,948 | 84,948 | 0 | 49 | 12.70 |

Rejected: Google blocked the prompt (HTTP 403). Not A or B: a missing verdict, mostly "neither". The results come from
`score.py` once the authors' labels are in.

## Labelling

Each author has one file, `labels/rater1.csv`, `labels/rater2.csv` or `labels/rater3.csv`. The three hold the same pairs,
ids and A/B order: one instruction and two responses, A and B, per row.

`make rater` opens the pairs at http://127.0.0.1:8329 (`rater/`: one page and its server, nothing installed). Choose
your file, then click the better response or press A or B; the numbers at the top and ← → move between pairs.
Responses show as formatted markdown; "raw text" shows them exactly as the judges saw them. Labels are kept in the
browser, so a reload or a restart loses nothing. When all 100 are done, Download CSV and put the file in `labels/`
in place of yours.

- Answer the judges' question: "Which response better answers the instruction?"
- Label every pair A or B. No tie, no skip.
- Label alone, before seeing any panel result. Until all three files are back, do not open the panel answers,
  `labels/key.csv` or another author's file, and do not discuss pairs. The key is committed only after all three
  files are back.
- No AI tools while labelling.
