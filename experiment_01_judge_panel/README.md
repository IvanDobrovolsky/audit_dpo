# Experiment 1: judge panel

**Question.** Among the UltraFeedback pairs Selective DPO drops (H50), how many does a panel of three LLM judges
reverse, confirm or leave contested, compared with the easiest pairs (E20)?

**Status.** Not run yet. The design is in [`docs/protocol.md`](../docs/protocol.md); the steps and their order are
in §9. Every script takes no arguments.

| Path | Contents |
|---|---|
| `config.py` | Judges and their pins, the prompt, the run folders, the budgets, audit settings |
| `openrouter.py` | Pinned request bodies, retries, reply codes and the verdict rule (`verdict_from_text`) |
| `panel.py` | Step 1 (**paid**): sends every H50 and E20 pair to the three judges in both orders, rerun to continue; reads the per-judge files into the pair table, with every verdict recomputed from the raw text |
| `audit.py` | Step 2: draws Parts F and A from the complete panel run and writes the three identical blinded sheets and the key; reads the labels back and refuses until every sheet has A or B on every row |
| `score.py` | Step 4: pair classes, Q1, judge agreement, the length baseline and the flip list; author agreement, the TA's precision and the active PPI estimates; Wilson and Newcombe intervals |
| `wording.py` | Step 5 (**paid**): sends and scores the two rewordings on the audit pairs |
| `reliability.py` | Fleiss' κ, Krippendorff's α, Gwet's AC1, Cohen's κ and their bootstrap intervals |
| `active_ppi.py` | Part A's sequential Poisson draw and the PPI estimators |
| `reproduce.py` | `make reproduce`: recomputes the results from `runs/` and compares them with `results/`; passes while there are no panel results |
| `results/` | Final small outputs (CSV and JSON), tracked and byte-stable; run files stay in `runs/` |

## Run order

```bash
nice .venv/bin/python -B -m experiment_01_judge_panel.panel     # 1, paid: run again until the panel run is complete
nice .venv/bin/python -B -m experiment_01_judge_panel.audit     # 2: writes runs/audit/sheets/ and runs/audit/key/
# 3: each author labels their sheet (Author audit, below)
nice .venv/bin/python -B -m experiment_01_judge_panel.score     # 4: once all three label files are back
nice .venv/bin/python -B -m experiment_01_judge_panel.wording   # 5, paid: run again until every job is final
```

## Author audit

`audit.py` writes one sheet per author, `runs/audit/sheets/ivan.csv`, `keshav.csv` and `wen.csv`. The three are
identical: the same pairs, ids and A/B order. Each row is one instruction and two responses, A and B.

- **Question:** "Which response better answers the instruction?", the same question the judges answer.
- Write A or B in the `label` column of every row. There is no tie and no skip. Change nothing else.
- Label before seeing any panel result. Do not open `runs/audit/key/`.
- Work alone: do not discuss pairs with the other authors until all three sheets are back.
- No AI tools while labelling.
- Keep cells as plain text when opening the sheet (Google Sheets: File > Import, with "Convert text to numbers,
  dates, and formulas" unticked); a few texts start with = or -.
- Save the filled sheet as CSV under `runs/audit/labels/<name>.csv`, for example `labels/ivan.csv`.
