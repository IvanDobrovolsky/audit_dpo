# Study plan

**Are Hard Examples Hard or Mislabeled? An Analysis of Discarded Pairs in Direct Preference Optimization**
(title of the submitted pre-analysis plan; the repo's working title is "... A Label-Swap Test of Discarded Pairs ...")

- **Authors:** Ivan Dobrovolskyi, Keshav Shivam, Wen Han Mei.
- **Deliverables:** CS329H pre-analysis plan (PAP), submitted to Gradescope on 2026-11-04; paper and code due
  2026-12-03; ICLR 2027 workshop paper (deadline about 2027-02-01).
- **Status (2026-11-06):** the PAP is submitted. Experiment 1 (judge panel) is done (§11). No judge checks on the new
  panel, no paid panel run and no training have run yet.

The PAP is the registration. This file describes its design and adds repo details the PAP does not contain, each
marked as added after submission. Motivation, the gap and Experiment 1's full results are in
`docs/research-brief.md`. The judge-check rules are in `docs/protocol.md` (written for the Experiment 1 panel; see
§12). Pins and constants live in `dpoaudit/constants.yaml`. Labels: **[verified]** means recomputed from raw data or
read in the source. **[agent-reported]** means not yet re-checked.

## 1. What the submitted plan commits to

| Item | Commitment (PAP section) |
|---|---|
| Questions | **Q1:** how many dropped pairs are mislabeled, contested or actually hard? **Q2:** does fixing the mislabeled pairs beat dropping them (Selective DPO) or keeping them (DPO)? **Q3:** how much of the ranking, and of the gain, comes from response length? (§1) |
| Data and selector | UltraFeedback, 1 epoch. Selective DPO's existing difficulty scores, τ = 50. We reproduce DPO and Selective DPO (§1, §3.2, §3.5) |
| Audit DPO | Three judges from different providers: Claude, Llama and Gemini. Flip a label only when all three agree. Disagreement means contested; the pair keeps its label. Count reversed, confirmed and contested among the dropped pairs, against the easiest pairs (§3.3) |
| Judge prompt | Rubric-free pairwise prompt: which response better answers the user prompt (§3.3) |
| Author audit | The three authors label 100 pairs; agreement by Fleiss' κ (§3.3) |
| Length controls | Rand-50, Len-50 and Easy-Len-50 (§3.4) |
| Training | Qwen3 0.6B and 1.7B from SFT checkpoints, 3 seeds, six arms (§3.5) |
| Implementation | Data, training and evaluation pipelines from scratch in PyTorch; an off-the-shelf trainer first as the risk mitigation (§3.5.1, §4) |
| Evaluation | AlpacaEval 2.0 (805 prompts), Arena-Hard-Auto (500), MT-Bench (80) (§3.6) |
| Compute | About 60 A100 GPU hours (about $200) and about $80 of judge API (§3.5.2) |
| Timeline and roles | Nov 5–14, Nov 14–21, Nov 21–28, Nov 28–Dec 3; Ivan, Keshav and Wen as in §8 (§4) |

## 2. Added after submission, before any training

These are repo details the PAP does not contain. They are fixed before any training run and before the paid panel
run. They do not change the PAP's design.

- **Judge checks gate the paid run.** Each judge is tested on known-answer data, RewardBench 2 (RB2) and HelpSteer3
  (HS3), before the panel judges any UltraFeedback pair at scale (§3.4).
- **Unanimity means 6 of 6.** Three judges × both answer orders all prefer the UF-rejected answer (§3.3).
- **Score ties are never flipped** (§3.3).
- **Q3 decision rule with δ = 2 LC points** (§7). It was in Keshav's draft and left out of the submitted PDF.
- **An intended Q2 rule** (§7), not yet agreed by the team.
- **Optional, not committed:** random-flip and length-matched-flip placebo arms (§4).
- **Open item:** the API cost of the benchmark judges is not in the PAP budget (§9).

## 3. Design

### 3.1 Data and selector

- **Data:** UF-binarized `train_prefs` (pinned revision). It has 61,135 rows, of which 7,387 (12.1%) are score
  ties. The 22 rows of 11 duplicated prompt_ids are dropped [verified].
- **Selector:** Selective DPO's released Qwen2.5-7B `learning_order`, so no reference training is needed.
  - The join gives **N = 60,679**. The 434 unmatched pairs all have identical chosen and rejected text [verified].
  - Sort by (learning_order, prompt_id); higher means harder. τ = 50 splits the kept half (Easy-50) from the
    dropped half (H50).

| Slice | Pairs | Score ties | UF gap ≤ 0.5 | Median chosen − rejected length (chars) |
|---|---|---|---|---|
| E20, easiest 20% (the "easiest pairs" for Q1) | 12,135 | 771 (6.4%) | 21.8% | +643 |
| H20, hardest 20% | 12,135 | 2,690 (22.2%) | 49.0% | +18 |
| H50, the half Selective DPO drops | 30,339 | 5,051 (16.6%) | 38.4% | +3 |

All cells [verified]. The panel frame is H50 ∪ E20, **42,474 pairs**.

### 3.2 Judges

No model trained on UF is used as a judge. Thinking or reasoning is off for every judge.

| Role | Production panel (PAP) | Experiment 1 panel (history) |
|---|---|---|
| Claude judge | Claude Haiku 5.5 ($0.10 / $0.50 per M tokens) | J2 `claude-haiku-4-5-20251001` |
| Llama judge | Llama 3.3 70B ($0.20 / $0.52) or Llama 4 Scout ($0.10 / $0.30); the judge checks pick one | J3 Llama-3.3-70B-Instruct@6f6073b4, BF16, OpenRouter `novita/bf16` |
| Gemini judge | Gemini 3.1 Flash-Lite ($0.25 / $1.50) | none (it was Experiment 1's evaluator) |
| Other | none | J1 Mistral-Small-3.2-24B-Instruct-2506@95a6d26c, BF16, OpenRouter `parasail/bf16` |

Production prices are OpenRouter list prices on 2026-11-04. Exact model versions and endpoints are pinned in
`dpoaudit/constants.yaml` once the judge checks pass.

**Judge prompt.**
- **Primary:** rubric-free. It asks which response better answers the user prompt, to avoid rubric literalism. It
  does not exist in the repo yet.
- **Secondary (optional):** the Experiment 1 rubric prompt that restates UF's four aspects
  (`experiment_01_judge_panel/prompts/uf4_pairwise_v1.0/`).
- Both are label-blind: judges see no scores, notes, model names, ids, strata or dataset names. Forced A or B,
  temperature 0, raw responses logged, no content retries (a missing verdict is coded X).

### 3.3 Panel rule and strata

For each judge, the two answer orders combine into one code:
- **C:** both orders prefer UF-chosen.
- **R:** both prefer UF-rejected.
- **S:** the orders disagree.
- **X:** missing.

| Stratum | Rule | Treatment | Q1 reading |
|---|---|---|---|
| **Reversed** | All 6 verdicts R (**6/6 unanimity**), non-tie pair | Flipped in Audit DPO | mislabeled |
| **Confirmed** | All 6 verdicts C | Kept as labelled | actually hard |
| **Contested** | Judges disagree, or a judge's two orders disagree | Kept as labelled; reported separately | contested |
| **Missing** | Any X | Kept as labelled; bounds reported | — |
| **Score ties** | score_chosen = score_rejected | **Never flipped** | reported separately |

- **No 2-of-3 flips.** Frontier judges' errors correlate at 0.42–0.56 (arXiv 2609.22512), so two judges count as
  only about 1.3–1.4 independent ones. The rule is never relaxed after seeing UF data.
- **Coverage:** H50 ∪ E20 × 3 judges × 2 orders, 84,948 calls per judge. Raw outputs are archived the same day.

### 3.4 Judge checks and author audit

**Judge checks (added after submission; the gate before the paid run).**
- Each judge runs on known-answer RB2 items (Focus, Math) and on HS3 human near-ties, in both orders.
- Measured per judge: accuracy, position following, valid-output rate and retest agreement.
- The thresholds are the Tier A/B gates in `docs/protocol.md` §1. That protocol was written for the Experiment 1
  panel and rubric prompt, so it must be revised for the production panel and the rubric-free prompt (§12).
- The checks choose between the two Llama models.
- The paid panel run starts only after the checks pass and the team gives a go-ahead against a hard cap.

**Author audit (PAP §3.3).**
- The three authors label 100 pairs, blind to the UF label and to the panel's verdict.
- Agreement among the authors is Fleiss' κ. We also report how often the authors side with the panel, including when
  the panel picks the shorter response.
- The design is pre-registered before labelling. `docs/protocol.md` §6 holds a 75-pair draft (v2); it must be
  resized to 100 pairs (§12).

### 3.5 Length-controlled subsets (Q3)

| Subset | Construction |
|---|---|
| Rand-50 | A random half of the training data |
| Len-50 | A random half that matches the length distribution of Selective DPO's kept half |
| Easy-Len-50 | Sort pairs into 10 total-length deciles; rank pairs inside each decile by Selective DPO's existing scores; keep the easiest half of each decile |

Keshav and Wen own this part, and its details may still change.

**Experiment 3 (length vs hardness)** is the CPU-only analysis that motivates Q3. It counts, from released files, how
Selective DPO's difficulty score tracks length (`experiment_03_length_vs_hardness/length_vs_hardness.py`):
- the score adds up over every token, so long pairs land at both ends of the ranking and short pairs fill the
  dropped middle;
- on chat prompts the kept pairs mostly have the longer answer chosen; on task prompts it is the shorter one
  (`docs/research-brief.md` §3.4, §3.7).

## 4. Experiment 2 (label-swap training): arms

Every arm trains for 1 epoch on its UltraFeedback subset, at both sizes, with 3 seeds: 6 arms × 2 sizes × 3 seeds =
36 runs.

| # | Arm | Training data | Role (PAP) |
|---|---|---|---|
| 1 | DPO | All pairs, UF labels | control |
| 2 | Selective DPO | Easy-50 (the kept half) | control |
| 3 | Audit DPO | All pairs; the panel's unanimous reversals in H50 flipped | ours |
| 4 | Rand-50 | A random half | control |
| 5 | Len-50 | A length-matched random half (§3.5) | ours |
| 6 | Easy-Len-50 | The easiest half within each length decile (§3.5) | ours |

- Arm 3's training set is the repo's reading of the PAP. The PAP does not say whether Audit DPO keeps the whole
  audited half (§12).
- **Optional, not committed** (workshop if time and budget allow): the same number of random flips, and of
  length-matched flips, as Audit DPO makes. They would show whether the gain comes from *which* pairs are flipped.

## 5. Models and training

- **Policy:** Qwen3 0.6B and 1.7B, starting from SFT checkpoints. One SFT checkpoint per size is shared by every arm
  and serves as the DPO reference. Which SFT checkpoint to use is open (§12); the earlier repo plan was to SFT
  Qwen3-Base on UltraChat-200k.
- **Implementation:** the PAP commits to pipelines written from scratch in PyTorch. The first DPO runs use an
  off-the-shelf trainer (TRL), so the other experiments do not wait on the from-scratch code. The from-scratch
  trainer must reproduce the TRL result before its numbers are used.
- **Repo defaults (added after submission; tune once on the DPO arm, then freeze):** full fine-tune, β = 0.1,
  maximum length 1,024 tokens; truncated pairs are flagged.
- **Hardware:** all training runs on a cloud A100 host, never on a laptop.
- **Lessons from 51 Stanford CS224R final-project reports** (2026-10-15; student work, not peer-reviewed, so
  [agent-reported] and not cited as evidence):
  - their default project used almost our setup (Qwen2.5-0.5B, DPO on UF-binarized), and DPO's gain over SFT was
    small and fragile at that size;
  - what worked: β about 0.1, learning rate 1e-6 to 5e-6, one epoch, effective batch 32–64, full fine-tune,
    sequences of 1,024 tokens or more;
  - what failed: truncating to 256 or 512 tokens, a learning rate of 3e-5, tiny batches, and training at one length
    while generating at another.

## 6. Evaluation

- **Benchmarks:** AlpacaEval 2.0 (805 prompts), Arena-Hard-Auto (500) and MT-Bench (80).
- **Primary metrics:** raw win rate, length-controlled (LC) win rate, mean and standard deviation of response length,
  and MT-Bench turn-1 and turn-2 scores.
- **Across sizes:** Pareto curves of each metric against average output tokens, for the two model sizes.
- **Secondary:** validation-loss curves, KL(π_θ ‖ π_ref) across sequence length, and judge agreement rates for
  Audit DPO.
- **Benchmark judge:** not named in the PAP, and its API cost is not budgeted (§9, §12). Gemini 3.1 Flash-Lite is now
  a panel judge. Using it as the benchmark judge too would let Audit DPO win by matching the panel's taste. In
  Experiment 1 it agreed with 36 of 45 panel reversals (§11).

## 7. Analysis rules

- **Unit:** one training run (seed). Bootstrap over prompts within a run. Never pool answer orders or judges into
  one binomial.
- **Q1 (PAP):** count reversed, confirmed and contested pairs among the dropped half (H50) and among the easiest
  pairs (E20), with Wilson 95% CIs. Report by difficulty decile, with score ties shown separately.
- **Precondition for Q2 and Q3:** Selective DPO must beat DPO in our setup. If it does not, the other comparisons
  are reported as exploratory (§10, K1).
- **Q2 (intended rule; added after submission, not yet agreed by the team):** compare Audit DPO with Selective DPO
  and with DPO on LC win rate, using the same δ = 2 LC points as Q3.
  - Audit DPO > both: fixing beats dropping and keeping.
  - Audit DPO ≈ Selective DPO, and both > DPO: fixing is as good as dropping and keeps the data.
  - Audit DPO ≈ DPO < Selective DPO: dropping is better; the flips do not help.
  - Anything else: unclear.
  - "≈" as in Q3; ">" means the 90% CI of the difference lies entirely above 0. The team settles the wording before
    training.
- **Q3 (added after submission; from Keshav's draft, left out of the submitted PDF):** δ = 2 LC points; two arms are
  "≈" when the 90% CI of their difference lies within ±δ.
  - Len-50 ≈ Selective DPO, and both > Rand-50: the gain is mostly length.
  - Selective DPO > Len-50, and Len-50 ≈ Rand-50: the ranking matters beyond length.
  - Anything else: unclear.
  - Easy-Len-50 ≈ Selective DPO would mean the ranking's gain survives once length is controlled.
- **Seeds:** 3 per arm. With 3 seeds, small differences will often fall in "unclear". Report seed spread for every
  arm.
- **Planned figures:**
  - Q1: composition of H50 by difficulty decile (reversed, confirmed, contested, missing; score ties hatched);
  - Q2 and Q3: LC win rate for each arm with seed dots and 95% CIs, and the Pareto curves of §6;
  - Experiment 3: hardness percentile against pair length.

## 8. Timeline and roles

| Dates | Milestone (PAP §4) |
|---|---|
| Nov 5–14 | Data ingestion and DPO training pipeline complete |
| Nov 14–21 | Selective DPO baselines complete |
| Nov 21–28 | Audit DPO and length-control implementations complete |
| Nov 28–Dec 3 | Paper writing, evaluation, analysis and figures. Course submission Dec 3 |
| Dec 4–Feb 1 | Workshop version (repo plan, not in the PAP) |

- The Audit DPO arm needs the panel's verdicts before Nov 21–28, so the judge checks and the paid panel run must
  finish inside the earlier weeks.
- The Dec 3 submission also needs a contribution statement (team of three) and three 150-word AI disclosures
  (integrity, AI-use reflection, impact statement). Missing disclosures cost 10% of the course grade.

| Person | Owns (PAP §4) |
|---|---|
| Ivan | Selective DPO baselines; Audit DPO judge pipeline |
| Keshav | DPO training pipeline; evaluation pipeline |
| Wen | Data ingestion pipeline; length-control experiments and analysis |
| All | Running experiments, analysis, figures, code and paper |

## 9. Budget

| Line | Estimate | Source |
|---|---|---|
| Experiment 1 (done) | $3.71 spent | `experiment_01_judge_panel/` |
| Training, 36 runs | About 60 A100 GPU hours, about $200 | PAP §3.5.2 |
| Panel run, H50 ∪ E20 | About $80 (84,948 calls per judge, about 1,550 input tokens per call) | PAP §3.5.2 |
| Judge checks (RB2, HS3) | Not yet priced | open |
| Benchmark judge API | Not in the PAP; not yet priced | open |

- Every paid stage needs a hard cap, a script-side ledger guard and the team's go-ahead.
- Re-price GPU hours and API tokens before spending.

## 10. Kill criteria and risks

| ID | Trigger | Response |
|---|---|---|
| K0 pipeline | The DPO pipeline does not produce strong models: DPO fails to beat SFT clearly at either size, or the from-scratch trainer does not reproduce the off-the-shelf result | Use the off-the-shelf trainer for all reported runs; report the from-scratch trainer separately. This is the PAP's main risk |
| K1 no Selective DPO gain | Selective DPO does not beat DPO in our setup | Report a non-replication. Q1 still stands; Q2 and Q3 comparisons become exploratory |
| K2 panel invalid | A judge fails the judge checks (§3.4) | Llama judge: switch to the other Llama candidate and re-check. Claude and Gemini judges have no named fallback yet (§12). Otherwise report the composition as contested and drop Audit DPO's flips |
| K3 few reversals | Fewer than 8% of H20 pairs reversed | Report an upper bound on label error; Audit DPO becomes a small change to DPO |
| K4 panel = length detector | More than 75% of reversals have the longer UF-rejected answer | Report the Audit DPO effect as length-mediated; the length-matched flip placebo (§4) becomes the most useful optional arm |

- **After Experiment 1** [verified, on the Experiment 1 panel and rubric prompt]: K3 forecasts a pass (24.6% of H20
  non-tie pairs reversed). K4 is a live risk: in 40 of 49 reversals the UF-rejected answer was the longer one
  (81.6% [68.6, 90.0]).
- **Circularity.** A panel judge that also scores the benchmarks favours Audit DPO (§6).
- **Correlated judges.** Unanimity limits false flips, but correlated errors still pass it. The author audit is the
  check.
- **Evaluator position bias.** Cheap judges often flip when the order is swapped; check position consistency of the
  benchmark judge before use.
- **A null is still a paper.** Q1's composition count stands whatever the training results show.

## 11. Experiment 1 (judge panel), history

Experiment 1 ran on 2026-10-04 with the Experiment 1 panel in §3.2 and the rubric prompt. It used 3 judges × 2 orders
on 517 items: 199 H20 non-tie, 197 E20 non-tie and 121 RB2 items. It cost $3.71, including a $1.98 cross-check.
Results are in `experiment_01_judge_panel/results/` and `experiment_01_judge_panel/report.md`. Strata and length
shares were recomputed from `raw/` [verified].

| Result | What it means now |
|---|---|
| H20 non-tie: 49 of 199 reversed (24.6% [19.2, 31.1]), 46 confirmed, 100 contested, 4 missing. E20: 0 of 197 reversed | Q1 is likely to find reversals. Half of H20 non-tie pairs are contested |
| In 40 of the 49 reversals, the UF-rejected answer is the longer one (81.6% [68.6, 90.0]), against 48.2% for H20 non-tie overall | K4 is a live risk |
| 41 of the 49 reversals are also reversed by ≥ 3 of 4 other models. GPT-4.1 reverses 37 of 45. Gemini 3.1 Flash-Lite reverses 36 of 45 | The reversals hold across models, but Gemini agrees with the panel, so it should not also be the benchmark judge (§6) |
| Position following on RB2: J1 25.6%, J2 22.0%, J3 22.3% | Position following must be checked for each production judge (§3.4) |
| First-attempt validity: J1 66%, J3 77%; content validity ≥ 99.5% for all three judges | The runner counted HTTP 429/5xx transport retries as attempts [verified, `run_panel.py`]. Count only content-invalid outputs |
| The 517 items came from the judge-panel calibration's seed and hash purposes | The judge checks need a fresh seed |

None of these numbers carries over to the production panel or the rubric-free prompt. They have to be measured again.

## 12. Decisions open

1. **Llama judge:** Llama 3.3 70B or Llama 4 Scout, decided by the judge checks. Pin the version, endpoint and
   tokenizer (the Llama-3.3 licence on Hugging Face is still to be accepted).
2. **Revise `docs/protocol.md`** for the production panel and the rubric-free prompt: gate thresholds, the fresh
   seed, counting only content-invalid outputs, and the HS3 tie definition (the old rule matches 0 of 38,459 HS3 train
   pairs [verified]). Name fallbacks for the Claude and Gemini judges.
3. **Write the rubric-free prompt** and hash it. Decide whether the rubric prompt runs as a secondary comparison.
4. **Production runner** (Ivan): harden `experiment_01_judge_panel/run_panel.py` or build the staged pipeline in
   `dpoaudit/`, with batch support, approval files, the ledger guard, a kill switch and raw-output archiving.
5. **Cost and cap** for the judge checks and the panel run, approved by the team before any paid call.
6. **Benchmark judge** and its API cost (§6, §9).
7. **Audit DPO training set:** all pairs with H50 reversals flipped (the repo reading in §4), or another reading.
8. **SFT checkpoints:** our own SFT on UltraChat-200k, or released Qwen3 SFT checkpoints.
9. **Q2 rule wording** (§7), agreed before training.
10. **Author audit:** resize the draft to 100 pairs, fix its strata and Fleiss' κ analysis, and ask the course staff
    about IRB review before any labelling.
11. **GPU host:** GCP is preferred; Vast is the fallback.
12. **Optional placebo arms** (§4): run them for the workshop or not.
