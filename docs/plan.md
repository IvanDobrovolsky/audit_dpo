# Study plan

**Are Hard Examples Hard or Mislabeled? An Analysis of Discarded Pairs in Direct Preference Optimization**
(title of the submitted pre-analysis plan).

- **Authors:** Ivan Dobrovolskyi, Keshav Shivam, Wen Han Mei.
- **Deliverables:** pre-analysis plan (PAP), submitted 2026-11-04; paper and code due 2026-12-03; ICLR 2027
  workshop (deadline about 2027-02-01).

The PAP is the registration. This file follows it section by section and adds nothing to the design. Questions the
PAP leaves open are listed in §8 for the team. The judge panel's rules, made concrete enough to run, are in
`docs/protocol.md`.

## 1. Questions (PAP §1)

- **Q1:** How many of the dropped pairs are mislabeled, how many are contested between different preferences, and how
  many are actually hard?
- **Q2:** Does fixing the mislabeled pairs give a better model than dropping them (Selective DPO) or keeping them
  (DPO)?
- **Q3:** How much of the ranking, and of the gain, comes from response length?

## 2. Selective DPO (PAP §3.2)

Selective DPO scores each UltraFeedback pair by its held-out DPO validation loss and drops the hardest τ = 50%. The
PAP's Easy-Len-50 uses "Selective DPO's existing scores". The code uses Selective DPO's released Qwen2.5-7B ordering
for every subset and for the judge panel, so no scoring models are trained. After the join, N = 60,679 pairs
[verified].

## 3. Audit DPO (PAP §3.3)

- Three judges, one per provider (Claude, Gemini, Llama), with a rubric-free pairwise prompt.
- A label is flipped only when all three agree. Pairs they disagree on are contested and keep their label.
- The audit covers only the pairs Selective DPO drops (PAP §2). The easiest pairs are judged as the comparison for Q1.
- The three authors annotate 100 pairs, and agreement is measured with Fleiss' κ.
- The TA's advice on the prompt (Ed, 2026-11-08) is applied as follows: the same prompt for judges and authors, a
  forced A/B choice, both answer orders, a wording check after the main run, several agreement measures and the TA's
  precision.

Details: `docs/protocol.md`.

## 4. Length controls (PAP §3.4)

| Subset | Construction |
|---|---|
| Rand-50 | A random half of the training data |
| Len-50 | A random half matching the length distribution of Selective DPO's kept half |
| Easy-Len-50 | Sort pairs into 10 total-length deciles; keep the easiest half of each by Selective DPO's scores |

Wen owns this part (PAP §4). The subsets are built in Experiment 3 (`experiment_03_length_vs_hardness/`), which also
holds the CPU-only length count that motivates them.

## 5. Training (PAP §3.5)

Qwen3 0.6B and 1.7B from SFT checkpoints, 1 epoch on UltraFeedback, 3 seeds: 6 arms × 2 sizes × 3 seeds = 36 runs.

| # | Arm | Training data | Role |
|---|---|---|---|
| 1 | DPO | all pairs, UF labels | control |
| 2 | Selective DPO | the easier half | control |
| 3 | Audit DPO | all pairs, with the panel's H50 reversals flipped | ours |
| 4 | Rand-50 | a random half | control |
| 5 | Len-50 | a length-matched random half | ours |
| 6 | Easy-Len-50 | the easiest half of each length decile | ours |

- The data, training and evaluation pipelines are written from scratch in PyTorch (PAP §3.5.1). An off-the-shelf
  trainer runs first, to manage the PAP's main risk: a from-scratch pipeline that does not produce strong models
  (PAP §4).
- Compute: about 60 A100 GPU hours (about $200) and about $80 of API cost for the judges (PAP §3.5.2). Training runs
  on GCP (Vast as the fallback), never on a laptop.

## 6. Evaluation (PAP §3.6)

- Benchmarks: AlpacaEval 2.0 (805 prompts), Arena-Hard-Auto (500) and MT-Bench (80).
- Primary metrics: raw and length-controlled (LC) win rate; mean and standard deviation of response length; MT-Bench
  turn-1 and turn-2 scores. Pareto curves of each metric against average output tokens, across the two model sizes.
- Secondary metrics: validation-loss curves, KL(π_θ ‖ π_ref) across sequence length, and judge agreement rates for
  Audit DPO.

## 7. Timeline and roles (PAP §4)

| Dates | Milestone |
|---|---|
| Nov 5–14 | Data ingestion and DPO training pipeline |
| Nov 14–21 | Selective DPO baselines |
| Nov 21–28 | Audit DPO and length controls |
| Nov 28–Dec 3 | Paper, evaluation, analysis, figures |

| Person | Owns |
|---|---|
| Ivan | Selective DPO baselines; Audit DPO judge pipeline |
| Keshav | DPO training pipeline; evaluation pipeline |
| Wen | Data ingestion; length-control experiments and analysis |
| All | Experiments, analysis, figures, code and paper |

The Dec 3 submission also needs a contribution statement and the three 150-word AI disclosures (missing
disclosures cost 10% of the grade).

## 8. Open questions for the team

1. **Q2 and Q3 decision rules** are not in the PAP. Keshav's draft had one for Q3 (two arms are "≈" when the 90% CI
   of their LC difference lies within ±2 points). Agree on both before training.
2. **Census scope and cap:** judge all of E20 (12,135 pairs, 29% of the calls) or a hash sample of it; the cap for
   each paid run (guides in `constants.yaml`: $80 for the census, the PAP budget; $6 for the wording check, the
   prompt review's cap); the OpenRouter top-up.
3. **Which ordering defines the dropped half:** the released Qwen2.5-7B ordering (what the code uses) or one the team
   recomputes. Settle this before the census.
4. **Audit DPO training data:** all pairs with the H50 reversals flipped (the code's reading of PAP §3.3), or another
   reading.
5. **Author audit:** confirm the sample split (protocol §8: about 40 random H50 pairs, at least 50 flip-list pairs,
   5 H50 pairs the panel confirmed, 5 E20 anchors), schedule the labelling, and ask the course staff whether it needs
   IRB review.
6. **Benchmark judge** for AlpacaEval, Arena-Hard and MT-Bench, and its API cost, which is not in the PAP budget.
   Ideally it is not one of the panel's models.
7. **SFT checkpoints:** our own SFT, or released Qwen3 SFT checkpoints.
8. **GPU host:** GCP access.
9. **Score ties on the flip list.** 5,051 of the 30,339 H50 pairs (16.6%) are UF score ties [verified], whose
   chosen/rejected direction was set arbitrarily. The PAP's flip rule has no tie exception, so the code flips an H50
   tie the panel reverses (`judge_panel.flip_ties: true`). Keeping tie labels would be a deviation from the PAP.
   `score` writes the H50 Reversed ties as their own list, so either choice can be trained without rescoring. Decide
   before training.
10. **Reference-answer check** (prompt review, decision 4): compare the panel's pick with reference answers. FalseQA
    records have none [verified]; FLAN's need a matching rule. Build it, or drop it.
11. **Wording-check pool:** H50 pairs only (what the code draws) or E20 pairs too.
12. **Extras beyond the PAP, not built:** the reliability chain with Spearman's correction for attenuation
    (CS329H Lecture 14), and prediction-powered inference for the wrong-label share of H50
    (`angelopoulos2023prediction`, with inverse-inclusion weights from `zrnic2024active`). Both can be computed from
    the `score` and `audit-score` outputs if the team wants them.
13. **Placebo flips** (random or length-matched flips of the same number of labels): not among the PAP's six arms.
    Add them for the workshop, or not.
14. **Unused packages:** `anthropic`, `regex`, `tokenizers` and `transformers` are no longer imported by any kept
    code. Removing them (`uv remove`) changes `uv.lock`, so it waits for the team.
