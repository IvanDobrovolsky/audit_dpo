# Study plan

**Are Hard Examples Hard or Mislabeled? An Analysis of Discarded Pairs in Direct Preference Optimization**

- **Authors:** Ivan Dobrovolskyi, Keshav Shivam, Wen Han Mei.
- **Deliverables:** pre-analysis plan (PAP), submitted 2026-11-04; paper and code due 2026-12-03; ICLR 2027
  workshop (deadline about 2027-02-01).

## 1. Questions (PAP §1)

- **Q1:** How many of the dropped pairs are mislabeled, how many are contested between different preferences, and how
  many are actually hard?
- **Q2:** Does fixing the mislabeled pairs give a better model than dropping them (Selective DPO) or keeping them
  (DPO)?
- **Q3:** How much of the ranking, and of the gain, comes from response length?

## 2. Selective DPO (PAP §3.2)

Selective DPO (`gao2025principled`) scores each UltraFeedback (UF) pair by its held-out DPO validation loss and drops
the hardest τ = 50%, as pairs that hinder alignment "by exceeding the model's capacity" [verified]. The loss is
computed against the label, so it also rises when the label is wrong, a tie or a close call. The PAP's Easy-Len-50
uses "Selective DPO's existing scores". The code uses Selective DPO's released Qwen2.5-7B ordering for every subset
and for the judge panel, so no scoring models are trained. After the join, N = 60,679 pairs [verified].

## 3. Audit DPO (PAP §3.3)

- Three judges, one per provider (Claude, Gemini, Llama), with a rubric-free pairwise prompt: the instruction, the
  two responses and one question, sent as a single user message (`docs/protocol.md` §4).
- A label is flipped only when all three agree, in both answer orders (all 6 verdicts). Pairs they disagree on are
  contested and keep their label.
- The audit covers only the half Selective DPO drops (H50; PAP §2). The easiest 20% (E20) are judged as the
  comparison for Q1. The census judges all of H50 and E20 (42,474 pairs) in both orders, with a cap of $80.
- The three authors annotate 100 pairs, and agreement is measured with Fleiss' κ. Code draws the pairs right after
  the census, in two parts of 50: Part F from the H50 pairs the panel reverses, for the TA's precision, and Part A
  from all of H50, drawn more often where the judges split. If the panel reverses fewer than 50, Part A takes the
  rest. The labelled pairs and the census verdicts give the share of H50 the authors reverse, by prediction-powered
  inference (CS329H Lecture 14; Angelopoulos, Duchi and Zrnic 2023; `zrnic2024active`). PPI and active sampling go
  beyond the PAP.
- The TA's prompt advice (Ed, 2026-11-08) adds: the same prompt for judges and authors, a forced A/B choice, both
  answer orders, a wording check after the main run (two rewordings, on the audit pairs), several agreement measures
  and the TA's precision (how often the authors agree with a unanimous flip).

## 4. Length controls (PAP §3.4)

| Subset | Construction |
|---|---|
| Rand-50 | A random half of the training data |
| Len-50 | A random half matching the length distribution of Selective DPO's kept half |
| Easy-Len-50 | Sort pairs into 10 total-length deciles; keep the easiest half of each by Selective DPO's scores |

Experiment 3 (length vs hardness), in `experiment_03_length_vs_hardness/`, builds these subsets and holds the length
count that motivates them.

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

- The data, training and evaluation pipelines are written from scratch in PyTorch. An off-the-shelf trainer runs
  first, to manage the PAP's main risk: a from-scratch pipeline that does not produce strong models (PAP §4).
- Compute: about 60 A100 GPU hours (about $200) and about $80 of API cost for the judges. Training runs on GCP (Vast
  as the fallback).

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

1. **Q2 and Q3 decision rules** are not in the PAP. Candidate for Q3 (Keshav): two arms are "≈" when the 90% CI of
   their LC difference lies within ±2 points. Agree on both before training.
2. **OpenRouter top-up** before the census.
3. **Which ordering defines the dropped half:** the released Qwen2.5-7B ordering (what the code uses) or one the team
   recomputes. Settle this before the census.
4. **Audit DPO training data:** all pairs with the H50 reversals flipped (the code's reading of PAP §3.3), or another
   reading.
5. **Author audit:** schedule the labelling, and ask the course staff whether it needs IRB review.
6. **Benchmark judge** for AlpacaEval, Arena-Hard and MT-Bench, and its API cost, which is not in the PAP budget.
   Ideally it is not one of the panel's models.
7. **SFT checkpoints:** our own SFT, or released Qwen3 SFT checkpoints.
8. **GPU host:** GCP access.
9. **Score ties on the flip list.** 5,051 of the 30,339 H50 pairs (16.6%) are UF score ties [verified], whose
   chosen/rejected direction was set arbitrarily. The PAP's flip rule has no tie exception, so the code flips an H50
   tie the panel reverses (`FLIP_TIES = True` in `experiment_01_judge_panel/config.py`). Keeping tie labels would be
   a deviation from the PAP. `score_census.py` writes the H50 Reversed ties as their own list, so either choice can
   be trained without rescoring. Decide before training.
10. **Reference-answer check:** compare the panel's pick with reference answers. FalseQA records have none
    [verified]; FLAN's need a matching rule. Build it, or drop it.
11. **Wording-check rewordings:** the team approves the texts of the two rewordings before that run.
12. **Extra beyond the PAP, not built:** the reliability chain with Spearman's correction for attenuation
    (CS329H Lecture 14). It can be computed from the `score_census.py` and `score_audit.py` outputs if the team
    wants it.
13. **Placebo flips** (random or length-matched flips of the same number of labels): not among the PAP's six arms.
    Add them for the workshop, or not.

## 9. Results so far and cautions

**The 2026-10-04 run**, $3.70, an earlier panel (Mistral-Small-3.2, Claude Haiku 4.5, Llama-3.3-70B) with a rubric
prompt, on 199 hardest-20% and 197 easiest-20% non-tie pairs; code and logs at commit `cf2ed6f` [verified]:
- Unanimous reversals (6 of 6 verdicts): **24.6% [19.2, 31.1]** of hardest-20% non-tie pairs vs **0% [0, 1.9]** of
  the easiest 20%.
- In 82% (40 of 49) of reversals, UF-rejected is the longer answer. Length is the main rival explanation.
- 41 of the 49 reversals are also reversed by at least 3 of 4 other models, GPT-4.1 included.
- Reversals rise with Selective DPO's loss: 14% → 23% → 38% by tertile.

**UF facts** [verified]:
- The UF label is GPT-4's per-response critique score. It goes against GPT-4's own aspect ratings in 4.9% of the
  easiest-20% pairs vs 37.6% of the hardest 20%.
- 10 of UF's 17 generators are Llama-based and one (Bard) is Google, so our Llama and Gemini judges sometimes grade
  their own family.

**Cautions:**
- **"Tautological"** (in-class feedback): "hard" already means the model disagrees with the label, so more
  reversals in the hard set is expected. The result is the *size* and *makeup* of the hard set (mislabeled vs
  contested vs hard), and whether fixing beats dropping.
- **Panel ≠ truth.** Say *panel-reversed* until the author audit agrees. The TA's precision depends on how many
  labels are really wrong, which only the author audit can tell.
- **Prior work to cite, not claim:** Self-Curation (`lee2025preference`, flip-all on UF), Yeh et al.
  (`yeh2024reliable`, `yeh2025clean`), Skywork-Reward-V2 (`liu2026skyworkrewardv2`, flipped its discarded pool),
  Fantastic Bugs (`truong2025fantastic`). Selective DPO itself ran a label-flipping baseline on UF (Table 1, "only
  marginal" gains).
- **Words to avoid:** "first to flip rather than drop"; "small-margin pairs are noise"; "new theory".
- **Before Dec 3 and Feb 1:** re-check the gap against new ICLR 2027 submissions and NeurIPS 2026 workshop papers.
