# Study plan

**Are Hard Examples Hard or Mislabeled? An Analysis of Discarded Pairs in Direct Preference Optimization**
(title of the submitted pre-analysis plan).

- **Authors:** Ivan Dobrovolskyi, Keshav Shivam, Wen Han Mei.
- **Deliverables:** pre-analysis plan (PAP), submitted 2026-11-04; paper and code due 2026-12-03; ICLR 2027
  workshop (deadline about 2027-02-01).

The PAP is the registration. This file follows it section by section; anything the PAP does not contain is in §8.
The judge panel's rules are in `docs/protocol.md`. The longer earlier version of this file is archived in the
git-ignored `runs/archive-docs-2026-11-22/`.

## 1. Questions (PAP §1)

- **Q1:** How many of the dropped pairs are mislabeled, how many are contested, and how many are actually hard?
- **Q2:** Does fixing the mislabeled pairs give a better model than dropping them (Selective DPO) or keeping them
  (DPO)?
- **Q3:** How much of the ranking, and of the gain, comes from response length?

## 2. Selective DPO (PAP §3.2)

UltraFeedback, scored by held-out DPO validation loss; drop the hardest τ = 50%. We use Selective DPO's released
Qwen2.5-7B ordering, so no reference training is needed (N = 60,679 pairs after the join [verified]).

## 3. Audit DPO (PAP §3.3)

Three judges (Claude, Gemini, Llama) with a rubric-free prompt. A label is flipped only when all three agree;
disagreements are contested and keep their label. A 100-pair author audit with Fleiss' κ checks the panel. Details:
`docs/protocol.md`.

## 4. Length controls (PAP §3.4)

| Subset | Construction |
|---|---|
| Rand-50 | A random half of the training data |
| Len-50 | A random half matching the length distribution of Selective DPO's kept half |
| Easy-Len-50 | Sort pairs into 10 total-length deciles; keep the easiest half of each by Selective DPO's scores |

Keshav and Wen own this part. Experiment 3 (`experiment_03_length_vs_hardness/`) is the CPU-only count that
motivates it.

## 5. Training (PAP §3.5)

Qwen3 0.6B and 1.7B from SFT checkpoints, 1 epoch on UltraFeedback, 3 seeds: 6 subsets × 2 sizes × 3 seeds = 36 runs.

| # | Training data | Role |
|---|---|---|
| 1 | DPO: all pairs, UF labels | control |
| 2 | Selective DPO: the easier half | control |
| 3 | Audit DPO: all pairs, the panel's H50 reversals flipped | ours |
| 4 | Rand-50 | control |
| 5 | Len-50 | ours |
| 6 | Easy-Len-50 | ours |

- Pipelines are written from scratch in PyTorch; an off-the-shelf trainer (TRL) runs first as the risk mitigation
  (PAP §3.5.1, §4).
- Compute: about 60 A100 hours (about $200) and about $80 of judge API (PAP §3.5.2). Training runs on GCP (Vast as
  the fallback), never on a laptop.

## 6. Evaluation (PAP §3.6)

- AlpacaEval 2.0 (805 prompts), Arena-Hard-Auto (500), MT-Bench (80).
- Primary: raw and length-controlled (LC) win rate, mean and SD of response length, MT-Bench turn-1 and turn-2
  scores; Pareto curves of each metric against average output tokens across the two sizes.
- Secondary: validation-loss curves, KL(π_θ ‖ π_ref) across sequence length, judge agreement rates for Audit DPO.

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

## 8. Added after submission

None of these changes the PAP's design.

- Unanimity means 6 of 6: three judges × both answer orders. Score ties are never flipped (`docs/protocol.md` §5).
- A judge calibration ran before the census (Stage 1a, $0.87; `docs/protocol.md` §8).
- **Q3 rule** (from Keshav's draft, left out of the PDF): δ = 2 LC points; two subsets are "≈" when the 90% CI of
  their difference lies within ±δ.
  - Len-50 ≈ Selective DPO, both > Rand-50: the gain is mostly length.
  - Selective DPO > Len-50 and Len-50 ≈ Rand-50: the ranking matters beyond length.
- **Q2 rule** (intended, not yet agreed by the team): same δ on LC win rate. Audit DPO > both: fixing wins. Audit DPO
  ≈ Selective DPO > DPO: fixing is as good as dropping and keeps the data. Audit DPO ≈ DPO < Selective DPO: dropping
  wins.
- **Precondition:** if Selective DPO does not beat DPO in our setup, Q2 and Q3 are reported as exploratory; Q1 still
  stands.

## 9. Risks

| Risk | Response |
|---|---|
| The DPO pipeline does not produce strong models (the PAP's main risk) | Report the off-the-shelf trainer's runs; the from-scratch trainer is reported separately |
| Few reversals | Report an upper bound on label error; Audit DPO becomes a small change to DPO |
| The panel mostly tracks length (Experiment 1: 82% of reversals had the longer UF-rejected answer) | Report the Audit DPO effect as length-mediated |
| The benchmark judge shares the panel's taste | It must not be a panel model |

## 10. Open decisions

1. Census cap and OpenRouter top-up.
2. SFT checkpoints: our own SFT, or released Qwen3 SFT checkpoints.
3. Benchmark judge and its API cost (not in the PAP budget).
4. Q2 rule wording, agreed before training.
5. GPU host: GCP access.
