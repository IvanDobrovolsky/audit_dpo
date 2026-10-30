# Study plan

**Are Hard Examples Hard or Mislabeled? A Label-Swap Test of Discarded Pairs in Direct Preference Optimization**

- **Authors:** Ivan Dobrovolskyi and two collaborators (names TBD).
- **Deliverables:** CS329H pre-analysis plan (PAP) due 2026-11-04; paper and code due 2026-12-03; ICLR 2027 workshop
  paper (deadline about 2027-02-01).
- **Status (2026-10-06):** Experiment 1 (judge panel) is done. The judge-panel calibration protocol is a draft and
  is not frozen. No training has run yet.

This is the plan the team executes. Motivation, the gap, Experiment 1's full results and the reference list are in
`docs/research-brief.md`. The calibration rules in full are in `docs/protocol.md`. Pins and constants live in
`dpoaudit/constants.yaml`. Labels: **[verified]** means recomputed from raw data or read in the source. **[agent-reported]**
means not yet re-checked, so re-check it before it goes in the paper. An unlabelled design choice is simply the plan.

## 1. Claim and decisive figure

- **Claim to test.** Take the UltraFeedback (UF) pairs that Selective DPO (arXiv 2502.09650) discards as too hard. Keep
  the pairs fixed and change only their labels. There are three treatments:
  - **fix:** flip the pairs an independent three-judge panel unanimously reverses;
  - **keep:** train on the UF labels as they are;
  - **discard:** drop the pairs.
- **Controls.** The same number of random flips and of length-matched flips. Every effect is reported net of them.
- **Second question: length** (proposed 2026-10-25; decision 18).
  - Selective DPO's difficulty score adds up over every token, so long pairs land at both ends of the ranking and
    short pairs fill the discarded middle.
  - On chat prompts the kept pairs mostly have the longer answer chosen; on task prompts it is the shorter one
    (`docs/research-brief.md` §3.4, §3.7).
  - The paper calls its length trend "not statistically significant" and lists a preference for longer responses as
    a limitation. A reviewer asked whether its selection is length-biased.
  - We test whether part of Selective DPO's gain is length: the length runs in §4 and the workstream in §3.6.
- **Fig. 2:**
  - hardness percentile against pair length for each of the four released orderings;
  - for each whole-dataset run, raw minus LC win rate against mean output length.
- **Fig. 1, left:** composition of the hard set by Selective DPO difficulty decile: reversed, confirmed,
  judge-contested and missing, with score ties hatched.
- **Fig. 1, right:** LC win rate vs SFT for each arm. Seed dots, mean ± 95% CI; hollow markers show the judge-free
  co-primary. The caption gives the band of F.

## 2. What Experiment 1 changes in this plan

Experiment 1 ran on 2026-10-04. It used 3 judges × 2 orders on 517 items: 199 H20 non-tie, 197 E20 non-tie and 121
RewardBench 2 (RB2) items. It cost $3.71, including a $1.98 cross-check. Results are in
`results/`. Strata and length shares were recomputed from `raw/` [verified].

| Result | Consequence for the plan |
|---|---|
| H20 non-tie: 49 of 199 reversed (24.6% [19.2, 31.1]), 46 confirmed, 100 judge-contested, 4 missing. E20: 0 of 197 reversed | K3 should pass (the line is 10.28%). Half of H20 non-tie pairs are contested, and they keep their UF label |
| In 40 of the 49 reversals, the UF-rejected answer is the longer one (81.6% [68.6, 90.0]), against 48.2% for H20 non-tie overall | K4b (≤ 0.75) is a live risk. That makes H-lenflip and C2b the sharpest test in the study |
| 41 of the 49 reversals are also reversed by ≥ 3 of 4 other models. GPT-4.1 reverses 37 of 45. The evaluator model (Gemini 3.1 Flash-Lite) reverses 36 of 45 | The reversals are robust, but the evaluator agrees with the panel. Circularity is real, so the judge-free co-primary carries equal weight (§6) |
| Position following on RB2: J1 25.6%, J2 22.0%, J3 22.3% | J1 sits on the A2 hard gate (≤ 0.25); see decision 6 |
| First-attempt validity: J1 66%, J3 77%. Content validity is ≥ 99.5% for all three judges | The runner counted HTTP 429/5xx transport retries as attempts [verified, `run_panel.py`]. A1 must count content-invalid outputs only (decision 2) |
| The 517 items came from the calibration's own seed and hash purposes | The registered calibration needs a fresh sample (decision 1) |

## 3. Design

### 3.1 Frame

- **Data:** UF-binarized `train_prefs` (pinned revision). It has 61,135 rows, of which 7,387 (12.1%) are score
  ties. The 22 rows of 11 duplicated prompt_ids are dropped [verified].
- **Selector:** Selective DPO's released Qwen2.5-7B `learning_order`, so no reference training is needed.
  - The join gives **N = 60,679**. The 434 unmatched pairs all have identical chosen and rejected text [verified].
  - Sort by (learning_order, prompt_id); higher means harder.
- **Sensitivity checks:**
  - the four-family consensus ordering;
  - a per-token re-rank, because |reference margin| tracks total length (Spearman 0.53);
  - an own-size 0.6B ordering (workshop).

| Slice | Pairs | Score ties | UF gap ≤ 0.5 | Median chosen − rejected length (chars) |
|---|---|---|---|---|
| E20, easiest 20% | 12,135 | 771 (6.4%) | 21.8% | +643 |
| H20, hardest 20% | 12,135 | 2,690 (22.2%) | 49.0% | +18 |
| H50, the half Selective DPO drops | 30,339 | 5,051 (16.6%) | 38.4% | +3 |

All cells [verified]. The panel frame is H50 ∪ E20, **42,474 pairs**.

### 3.2 Roles

Each role uses a family that appears nowhere else. No reward model trained on UF is used anywhere.

| Role | Model | Served by |
|---|---|---|
| Labeller (fixed) | GPT-4 (UF's labels) | not called |
| Selector | Qwen2.5-7B (released ordering) | not called |
| Policy | Qwen3-0.6B-Base (course), Qwen3-1.7B-Base (workshop) | cloud A100 |
| J1 | Mistral-Small-3.2-24B-Instruct-2506@95a6d26c, BF16 | OpenRouter `parasail/bf16` only. One endpoint, no end date: run its census early, in one stretch |
| J2 | `claude-haiku-4-5-20251001` | Anthropic Message Batches, or OpenRouter (decision 4). **Every J2 call must end by about Nov 25** |
| J3 | Llama-3.3-70B-Instruct@6f6073b4, BF16 | OpenRouter `novita/bf16`. Use `coreweave/fp16` only if any request exceeds Novita's 12,288-token context |
| J3 backup | GLM-4.5-Air@a24ceef6 | OpenRouter `novita/bf16`, reasoning off. Calibration only |
| Evaluator | `gemini-3.1-flash-lite` (3.1-flash-lite-05-2026) | Gemini API Batch, or OpenRouter flex (decision 12). Shuts down 2027-05-07 |
| Bracket | `gpt-4.1-2025-04-14` | OpenAI Batch. The labeller's family by design; its lean toward UF labels is measured |

**Judge prompt** (`experiment_01_judge_panel/prompts/uf4_pairwise_v1.0/`, hashed in `dpoaudit/constants.yaml`):
- Judges score on UF's four aspects and are forced to choose A or B.
- The prompt is label-blind: judges see no scores, notes, model names, ids, strata or dataset names.
- Decoding: temperature 0, at most 16 output tokens.
- No content retries: a missing verdict is coded X.

### 3.3 Panel rule and strata

For each judge, the two orders combine into one code:
- **C:** both orders prefer UF-chosen.
- **R:** both prefer UF-rejected.
- **S:** the orders disagree.
- **X:** missing.

| Stratum | Rule | Treatment |
|---|---|---|
| **Reversed** | All 6 verdicts R (**6/6 unanimity**), non-tie pair | Flipped in the fix arms. k = their count in the H sample |
| **Confirmed** | All 6 verdicts C | Kept. Pool for the anti-panel control and H-conf |
| **Judge-contested** | Judges disagree (AJ), or any judge's orders disagree (AO) | Keep the UF label; reported separately |
| **Missing** | Any X | Bounds reported |
| **Score ties** | score_chosen = score_rejected | **Never flipped** in any arm; orientation agreement tested against 0.5 |

- **No 2-of-3 flips.** Frontier judges' errors correlate at 0.42–0.56 (arXiv 2609.22512), so two judges count as
  only about 1.3–1.4 independent ones. Patterns like (R, R, S) are exploratory. The rule is never relaxed after
  seeing UF data.
- **Wording.** "Labeller error" is allowed only if gate B2 (human near-ties) passes and the reversal survives
  pointwise scoring for ≥ 2 judges. Otherwise say "panel-contested label". Proposed: replace the pointwise condition
  with the author audit's rules (`docs/protocol.md` §6; decision 17 in §12).

### 3.4 Judge-panel calibration (registered)

This run tests the instrument, not UF. Full rules are in `docs/protocol.md`.

- **Stages:** dry run ($0) → smoke test → Stage 1 battery → J3 decision (hash-logged before any J3 call on UF) →
  Stage 2 → retest at least 24 h later.
- **Stage 1 battery:**
  - RB2, 200 items: Focus 75 and Math 75 are gated; Precise IF 25 and Factuality 25 are reported only.
  - HelpSteer3 (HS3) "slight" human near-ties: 150.
  - Ties: 100 (definition open, decision 3).
  - The evaluator judges the battery and the UF sample, to measure its correlation with the panel and with J2.
- **Stage 2:**
  - UF sample of 500: 200 H20 non-tie, 50 H20 tie, 200 E20 non-tie and 50 E20 tie.
  - 9 empty-response controls, 30 identical-text controls (sent twice), and a pointwise arm.
- **Tier A hard gates (per judge):**
  - A1 validity;
  - A2 position following ≤ 0.25 on RB2 and on E20 non-tie;
  - A3 retest agreement ≥ 0.95;
  - A4 hidden input (prompt tokens equal the local render);
  - A5 cost within the cap.
- **Tier B gates (decided on the 95% CI):**
  - B1 RB2 accuracy ≥ 0.65;
  - B2 HS3-slight accuracy ≥ 0.65;
  - B3 manufactured unanimity on ties ≤ 0.10;
  - B4 precision ≥ 0.75;
  - B5 agreement α ≥ 0.40.
- **Failures.** A first failure triggers that judge's named remediation and a re-run on the reserve sample. A second
  failure triggers K2.
- **Before freezing.** Simulate the gates' joint operating characteristic. Freeze only if P(GO | adequate panel) ≥
  0.90 and P(GO | one inadequate judge) ≤ 0.10.
- **K3, K4 and the H − E difference are forecasts only.** No UF outcome triggers a remediation.
- **Author audit** (`docs/protocol.md` §6, draft v2): the three authors label, blind, 75 eligible H20 census pairs
  (40 panel-reversed in two length strata, 10 confirmed hard, 10 easy anchors, 15 contested), about 4 hours each.
  It measures how often humans side with the panel, including when the panel picks the shorter response.

### 3.5 Panel census and composition audit

- **Coverage:** H50 ∪ E20 × 3 judges × 2 orders, which is 84,948 calls per judge.
- **Order of work:** J1 first. All J2 calls run in one window. Raw outputs are archived the same day. Retest anchors
  are re-sent at the start, middle and end. A halt fires if calibration items flip by more than max(5%, 2× the retest
  rate).
- **Outputs:** Fig. 1 left. K3 and K4 are decided, and k is fixed for Experiment 2.
- **Reported judge quality** uses only held-out items: RB2 rows outside the calibration sample and reserve, plus a
  disjoint HS3 slice.
- **Composition audit (no GPU):**
  - reversal rate by UF score-gap bin and slice;
  - reversals by UF generator family (10 of the 17 generators are LLaMA-series);
  - overlap with a PLC-style self-flip rule;
  - Confident-Learning flags on H20;
  - which UF-binarized revision `learning_order` was built on;
  - the circularity gradient: J1-only vs J2-only reversals.

### 3.6 Workstreams (team of three; proposed)

| Workstream | Owner | Scope |
|---|---|---|
| Labels | TBD | Judge-panel calibration, census, composition audit, author audit (§3.4–3.5) |
| Training | TBD | SFT, the Experiment 2 grid, evaluation (§4–6) |
| Length | TBD | The free length analyses, the length runs in §4, output length and raw-vs-LC win rate for every run, and the HelpSteer3 human-label check |

- Training and Length share one training codebase and one run configuration. Agree on it before the warm-up.
- **Free length analyses** (CPU only, from released files):
  - the U-shape and the chat/task flip for all four orderings (`experiment_03_length_vs_hardness/length_vs_hardness.py`);
  - the split of the discarded half into ties, quiet, loud-against and loud-agree pairs
    (`runs/length-rescue-2026-10-22/`, to be moved into `experiment_03_length_vs_hardness/` once adopted);
  - length against human preference strength in HelpSteer3, by domain.
- More datasets (SHP, OpenAssistant, WebGPT, Chatbot Arena) need downloads, so they wait for a go-ahead (decision 19).

## 4. Experiment 2 (label-swap training)

**Rules**
- Each run uses 10,000 pairs at 0.6B.
- Within a seed, every label condition uses the same pairs, order and steps. Only labels change.
- k = the number of panel-reversed pairs in the H sample. Experiment 1 suggests about 19% of all H20 pairs.

Every run starts from the same SFT model and does one round of DPO. Within a seed, the hard-pair runs use exactly
the same pairs in the same order; only the labels change.

**The main comparison: the hard pairs (H20 sample)**

| Run | Pairs | Labels | Why | Seeds |
|---|---|---|---|---|
| H-orig ("keep") | hard | GPT-4's labels as given | the baseline | 8 |
| H-panel ("fix") | same | the k pairs the judges reversed are flipped | does fixing the labels help? | 8 |
| Discard (decision 8) | hard minus the reversed pairs | as given | is dropping as good as fixing? | 8 if run |
| H-randflip | same | k random pairs flipped | is it *which* pairs we flip, or any k flips? | 8 |
| H-lenflip | same | k pairs flipped, chosen to favour longer answers as much as the fix does | is the "fix" just "longer wins"? | 8 |
| Anti-panel | same | k pairs the judges *agreed with* are flipped | sanity check: breaking good labels should hurt | 4 |
| H-flipall | same | every label flipped | repeats Selective DPO's own test, on UF; a "small" effect is pre-registered | 4 |

**The easy pairs (what "good" looks like)**

| Run | Pairs | Labels | Why | Seeds |
|---|---|---|---|---|
| E-orig | easiest 20% | as given | the size of the easy-vs-hard gap | 8 |
| E-LM | easiest 40%, picked to match the hard set's length differences | as given | same gap, with length taken out | 8 |
| E-noised | easy | some labels flipped, until they agree with the judges as rarely as the hard pairs do | is it how many labels are wrong, or where they sit? | 4 |

**Narrower checks**

| Run | Pairs | Labels | Why | Seeds |
|---|---|---|---|---|
| H-conf vs E-conf | only pairs all judges agreed with, hard vs easy | as given | do hard pairs still hurt once the labels are confirmed right? | 4 + 4 |
| R-orig | 10,000 random pairs | as given | a normal training run, for reference | 3 |
| R-flip30 | same random pairs | 30% flipped at random | can our scoring even detect broken labels? | 4 |

**Whole-dataset version (what a practitioner would actually do)**

| Run | Pairs | Labels | Why | Seeds |
|---|---|---|---|---|
| Full | all pairs | as given | train on everything | 4 |
| Easy-50 | the easier half | as given | Selective DPO's recipe | 4 |
| Full, fixed | all pairs | reversed pairs in the discarded half flipped | fix instead of discard | 4 |
| Full, random | all pairs | the same number flipped at random | control for the line above | 4 |

**Length runs (second question; proposed, decision 18)**

| Run | Pairs | Labels | Why | Seeds |
|---|---|---|---|---|
| Rand-50 | a random half | as given | how much does halving the data matter on its own? | 4 |
| Len-50 | a random half matched to Easy-50 on length (total-length decile × which answer is longer × chat/task) | as given | is Selective DPO's gain the length profile of what it keeps? | 4 |
| Easy-50-LN | the easier half by a length-corrected score (difficulty rank within total-length decile) | as given | does the gain survive once length is taken out of the score? | 4 |

- **Reading:**
  - Easy-50 ≈ Len-50 > Rand-50: the gain is mostly length.
  - Easy-50 > Len-50 ≈ Rand-50: difficulty matters beyond length.
  - Easy-50-LN ≈ Easy-50: the length part of the score is harmless.
- **Caution:** earlier length-normalised selection rules did equally well or worse downstream (`yang2024preference`;
  Qi et al., arXiv 2508.04149; see `runs/hardness-length-2026-10-20/synthesis.md`). So Easy-50-LN is a test, not a
  proposed fix.
- **Logged for every run:** mean output length, raw and LC win rate.

- **Headline: fix vs keep vs discard**, each net of the placebos.
  - Panel flips beating random flips is nearly predictable whenever panel precision exceeds the base error rate.
  - Random switches alone cut harm from 7.63 to 4.96 in Probe-Based Attribution (arXiv 2602.11079) [verified].
  - The anti-panel control keeps the test sharp when random flips are near-null.
- **Run count at 0.6B:**
  - 91 runs: 87 base-grid runs plus 4 anti-panel runs.
  - 8 more if discard is a matched-N H20 arm.
  - 12 more if the length runs are adopted.
- **Workshop at 1.7B:** E-orig, H-orig, H-panel, H-randflip and H-lenflip, 4 seeds each (20 runs). 4B is optional
  stretch work only.

## 5. Models and training

- **Policy:** Qwen3-0.6B-Base (course paper) and Qwen3-1.7B-Base (workshop), both Apache-2.0.
  - Each is SFT'd from Base on UltraChat-200k.
  - One SFT checkpoint per size is shared by every arm. It serves as both the DPO reference and the win-rate
    baseline.
- **DPO:**
  - PyTorch + TRL, full fine-tune, β = 0.1, max length 1,024. Truncated pairs are flagged and analysed by stratum.
  - Learning rate and epochs are tuned once on R-orig, then frozen. Each run saves 4 checkpoints.
  - At 1.7B: fp32 master weights or 8-bit Adam.
- **Hardware:** all training runs on a cloud A100-40GB host (decision 16).
- **What the CS224R course reports tell us** (2026-10-15; 51 Stanford CS224R final-project reports read in full;
  student work, not peer-reviewed, so these numbers are [agent-reported] and are not cited as evidence):
  - The 2025 default project used almost our setup: Qwen2.5-0.5B, SFT on smol-smoltalk, DPO on UF-binarized,
    scored by the Nemotron-70B reward model.
  - **DPO's gain over SFT at 0.5B was small and fragile.** Head-to-head win rates over SFT ranged from about 52%
    to 76%, mostly on 100–500 prompts with one seed. Many teams saw no gain, or a loss, and some runs' loss barely
    left its starting value (ln 2). This is why K6 (§10) is a live risk: run the warm-up early and keep the switch
    to 1.7B ready.
  - **What worked:** β about 0.1, learning rate 1e-6 to 5e-6, one epoch, effective batch 32–64, full fine-tune,
    sequences of 1,024 tokens or more.
  - **What failed:** truncating to 256 or 512 tokens; a learning rate of 3e-5 (repetition loops); tiny batches;
    training at one length and generating at another.
  - **Length:** the reward-model judge favoured wordier answers, and one team's score more than halved when the
    generation length went from 512 to 1,024 tokens. This supports the length-controlled win rate, the judge-free
    co-primary, and logging output length for every run.
  - **"Hard" means different things across projects:** high loss against the label (Selective DPO), a near-zero
    margin (a curriculum project, which puts Selective DPO's hardest pairs in its *easy* bin), a small GPT-4 score
    gap, or the loss at the start of training (identical for every pair, so meaningless). An easy-first curriculum
    by score gap did worse than plain DPO at 0.5B.
  - **No overlap:** none relabels or flips UF pairs with judges, compares fixing with dropping, or uses random or
    length-matched controls.

## 6. Evaluation

- **Co-primary 1:** length-controlled (LC) win rate vs SFT, on about 1,200 prompts (805 AlpacaEval plus 400 UF
  test). The evaluator scores both orders.
  - The evaluator is from a family used nowhere else in the study (Google).
  - Settings: thinking MINIMAL, at least 256 output tokens. Empty or truncated output is invalid.
- **Co-primary 2 (judge-free):** implicit-reward accuracy on HelpSteer3 validation human-labelled pairs, near-ties
  included. The validation split is reserved for this use and never enters calibration.
- **A label claim needs both co-primaries.** In Experiment 1 the evaluator agreed with 36 of 45 panel reversals, so
  the LC win rate alone could reward H-panel for matching the panel's taste.
- **Secondary:** raw win rate, output length, IFEval, KL to the reference, degenerate-output rate, fit to the
  realized labels, DPO reward margin.
- **Bracketing on 20% of prompts:** GPT-4.1 (leans toward UF labels) and J1 (leans toward panel labels). A verdict
  must survive the judge biased against it. This is planned for the workshop, and for the course paper if the budget
  allows.
- **Evaluator checks before the PAP:** position consistency (K6) and whether temperature 0 is honoured. The
  evaluator–J2 correlation is measured during calibration.

## 7. Statistics

- **Unit.**
  - One DPO run (seed) yields one LC win rate and one judge-free accuracy.
  - Bootstrap over prompts within a run.
  - Never pool orders or judges into one binomial.
- **SESOI:** δ = max(2 LC points, 25% of R-orig's gain over SFT). It is frozen in the PAP after the warm-up.
- **Seeds:** 8 for the headline, placebo and E arms; 4 for the others. If the seed SD exceeds 2 points, move
  secondary seeds to the primary arms.
- **Power:** 8 seeds, a seed SD of 1.5 and 1,200 prompts give an MDE of about 2.7 points [agent-reported].
  - C1 (expected 4–8 points) and C2a (3–8) are detectable.
  - C2b (1–3) often is not. This is why the judge-free co-primary exists.

| Contrast | Definition | Role |
|---|---|---|
| C1 | E-orig − H-orig > 0 | Replication of easy-over-hard |
| Fix vs keep | H-panel − H-orig | Headline |
| Fix vs discard | H-panel − discard arm | Headline |
| C2a | H-panel − H-randflip > 0 | Net of random flips |
| C2b | H-panel − H-lenflip > 0 | Net of length-matched flips |
| Anti | H-orig − anti-panel > 0 | Label direction matters on confirmed pairs |
| C3 | E-LM − H-panel | Gap left after fixing |
| L1 | Easy-50 − Len-50 | Second question: gain beyond the length profile |
| L2 | Easy-50 − Rand-50 | Second question: gain beyond halving the data |
| L3 | Easy-50-LN − Easy-50 | Second question: effect of taking length out of the score |

- **Tests.** One-sided, Holm-corrected over the registered primary family (decision 9), and reported in points. A
  label claim needs C2a and C2b on both co-primaries.
- **Effect share, net of placebos:**
  - F_rand = (H-panel − H-randflip)/(E-LM − H-orig); F_len is defined the same way with H-lenflip.
  - The headline is the smaller of the two, reported as a band (< 0.25 / 0.25–0.75 / > 0.75) with a Fieller CI,
    and only if E-LM − H-orig ≥ 3δ.
- **Pre-registered forecast:**
  - F_signal ≈ 2r(2p − 1)/(s_E − s_H).
  - r = reversal share, from the census.
  - p = panel precision, from calibration.
  - s = 2a − 1, where a is a slice's label accuracy.

| Pattern | Verdict |
|---|---|
| C2a, C2b > 0 and F > 0.75 | Label error |
| C2 ≈ 0 and C3 > δ | Intrinsic difficulty, now with a valid test |
| C2 > 0 and C3 > δ | Partial; report F's band |
| H-panel ≈ H-lenflip > H-randflip | Length artifact |
| H-panel − E-LM > δ | Corrected close calls are best (low prior) |
| C1 ≤ 0 | No gap: non-replication plus the composition audit |

- **Theory used in Methods** (statements in `docs/research-brief.md` §4):
  - **Prop. 1:** Fisher information under flips; close calls lose their information as ε → ½.
  - **Prop. 2:** a classical noise-rate identity applied to DPO at step 0. The required wording is "a flip-all null
    cannot measure the noise share."

## 8. Phases and dates

| Phase | Dates | Work | Gate or output |
|---|---|---|---|
| Calibration set-up | Oct 6–8 | Production runner; fresh seed; A1, A2 and tie rules settled; J2 route funded; Llama licence; gate simulation; freeze and OSF hash | Frozen protocol |
| Judge-panel calibration | Oct 8–11 | Stage 1 (J3 decision), Stage 2, retest ≥ 24 h later; evaluator on battery and UF sample | Tier A/B gates; K2 |
| Optional OpenAI check | by Oct 20 | gpt-4-0613 (likely the UF labeller snapshot) on the calibration UF pairs; it shuts down Oct 23 | Labeller-snapshot agreement |
| Panel census | Oct 12–16 (buffer to Oct 23) | J1 first; J2 in one window; J3; reversed-set rerun; composition audit | Fig. 1 left; K3, K4; k |
| Experiment 2 warm-up | Oct 17–27 | SFT 0.6B; learning rate and epochs on R-orig; seed SD; E-orig vs H-orig × 3 (no label arms); R-orig vs R-flip30 | K1, K5, K6; δ; power |
| PAP | Oct 28 – Nov 4 | 3–4 pp. with course citations (lectures and chapters); OSF registration before any label arm; submit Nov 4 | Registered predictions, including F_signal |
| Experiment 2 confirmatory | Nov 5–22 | 0.6B grid (91 runs) plus evaluation. Close every J2 call by Nov 25, including any workshop needs | Fig. 1 right |
| Manuscript and code | Nov 23 – Dec 3 | Registered analysis; ≤ 8 pp.; a script-to-figure map; AI-use disclosure; contribution statement (a team of three) | Course submission Dec 3 |
| Workshop | Dec 4 – Feb 1 | SFT 1.7B; 20 runs; bracketing; ordering sensitivity; novelty re-sweep; 4-page cut; venue (ICBINB > Sci4DL > DATA-FM) | Submission about Feb 1 |

Re-run the novelty sweep before Nov 4 and before Feb 1. ICLR 2027 submissions become visible in mid-November, and
the Wibisono et al. NeurIPS camera-ready version is not yet public.

## 9. Budget

Prices: A100-40GB Flex-start at $2.02/h plus 15% slack [agent-reported; re-price before spending]. At on-demand
pricing ($3.67/h) the budget breaks. Every paid stage needs an approval recorded against the ledger caps.

| Line | Estimate |
|---|---|
| Experiment 1 (done) | $3.71 spent |
| Judge-panel calibration | $4.42 point, $9.84 worst case, evaluator included; ledger cap $6.00 |
| Optional OpenAI checks | gpt-4-0613 ≈ $24; GPT-4.1 lean check ≈ $3 [agent-reported] |
| Panel census, H50 ∪ E20 | ≈ $120 with J3 on Novita, ≈ $218 on CoreWeave. J2 accounts for ≈ $66 of this via Batches, or ≈ $139 synchronously via OpenRouter |
| Experiment 2 warm-up | 11 A100-h, ≈ $30 |
| Experiment 2 confirmatory (0.6B) | ≈ 73 A100-h plus the evaluator (≈ $40–55 [agent-reported]), ≈ $200 |
| Workshop (1.7B) | 50 A100-h, ≈ $115 |
| Length runs, if adopted (12 runs on half of UF each) | ≈ 25–30 A100-h, ≈ $60–70 [estimate scaled from the per-run average above; re-price] |
| **Total** | **≈ $475 (Novita) to ≈ $575 (CoreWeave)**, plus ≈ $73 if J2 runs through OpenRouter |

If the budget gets tight, cut in this order:
1. 1.7B at 3 seeds (−$25).
2. Drop H-conf and E-conf (−$15).
3. Practice block at 3 seeds (−$15).
4. Secondary arms evaluated on 805 prompts (−$8).
5. An H20 ∪ E20 panel instead of H50 ∪ E20 (about 57% of the census cost).

## 10. Kill criteria and risks

| ID | Trigger (when decided) | Response | After Experiment 1 |
|---|---|---|---|
| K1 no gap | Warm-up: E − H < 2δ at 0.6B | Make 1.7B primary before the PAP. If there is still no gap, register a non-replication plus the composition audit | Untested |
| K2 panel invalid | Calibration: a judge fails a Tier A/B gate twice | Swap J3 for GLM. Otherwise drop the label arms and report the composition as judge-contested | J1's A2 is borderline |
| K3 few reversals | Census: < 8% of all H20 reversed (non-tie rate < 0.1028) | Use the hardest 10%; report an upper bound on label error | Forecast pass: 24.6% |
| K4 panel = length detector | Census: Jaccard(panel flips, length flips) > 0.7, or > 75% of reversals have the longer UF-rejected answer | Report the effect as length-mediated | **Live risk:** 81.6% [68.6, 90.0] |
| K5 evaluation blind | Warm-up: R-flip30 not worse than R-orig by δ | Switch the evaluator or add prompts; nulls count as uninformative | Untested |
| K6 floor | Warm-up: R-orig − SFT < 6 LC points, or evaluator position consistency < 80% | Make 1.7B primary | Untested; CS224R reports suggest a real risk (§5) |

**Other risks**
- **J2 retirement:** the earliest possible date is about Dec 2. Finish every J2 call by about Nov 25 and archive raw
  outputs the same day.
- **J1's single endpoint:** if Parasail disappears, self-hosting at the pin is the only way to continue.
- **Circularity and correlated judges:** the defences are unanimity, measured φ and effective judge count, the
  judge-free co-primary, bracketing and the J1-only vs J2-only gradient. The placebos do not control for it.
- **Evaluator position bias:** cheap Gemini models often flip when the order is swapped, which threatens K6.
- **A null at 0.6B is still a paper.** "No gap" fits ICBINB. "A gap, but panel flips equal the placebos" fits
  Sci4DL. The composition audit and both propositions stand either way.

## 11. Exploratory idea

**Audit-budget capture curve.** If the panel audits only the hardest x% of pairs, what share of all reversals, and
of the fix gain, does it capture? This curve can be drawn from census data at no extra cost.

## 12. Decisions open

The first five block the calibration.

1. **Fresh seed for the registered calibration.** Experiment 1 used SEED `dpo-margin-audit|phase0|v1` and the same
   hash purposes as `dpoaudit/constants.yaml`. Because hash draws nest, the registered sample would re-select the 517
   items already judged and seen.
   - *Proposed:* register a new SEED string with the manifest, and count Experiment 1's items as development data
     only.
2. **A1 as a 2-pp difference.** Replace "H20 invalid rate ≤ 2× E20" with "H20 invalid rate − E20 invalid rate ≤ 2
   pp". The ratio is undefined when E20's rate is 0. Count only content-invalid outputs, since transport retries are
   not validity failures. Keep first-attempt content validity ≥ 0.98.
3. **Tie definition for HS3.** The protocol's rule ("every individual preference is 0") matches 0 of 38,459 pairs
   in the pinned HS3 train file [verified].
   - The 122 eligible single-turn, general, English pairs with overall_preference 0 are all annotator splits: 62
     are (−1, −1, +1), 58 are (−1, +1, +1) and 2 are (−1, +1). They measure disagreement, not equal quality.
   - Options:
     - TIE = RB2 Ties only (50 items);
     - add the 122 splits as a separate "human-split" set;
     - find another public source of true ties.
   - B3's sample size follows the choice.
4. **Budget for J2.** Choose between:
   - Anthropic Message Batches ($0.50/$2.50 per M tokens, with a funded account and a workspace cap): the census
     J2 line costs ≈ $66;
   - synchronous calls through OpenRouter, as in Experiment 1 ($1/$5 plus a 5.5% fee): ≈ $139.

   Either way, the window closes by about Nov 25.
5. **Production runner.** `experiment_01_judge_panel/run_panel.py` was a fast runner: synchronous J2,
   transport retries counted as attempts, several arms deferred. Before the calibration, either harden it or build
   the staged pipeline in `dpoaudit/` (frame → sample → render → ledger → submit → collect → parse → metrics),
   with:
   - batch support;
   - approval files and the ledger guard;
   - halt codes and a kill switch;
   - provider-metadata assertions;
   - the prompt-token match.
6. **A2 for J1.** J1 scored 25.6% on RB2, over the 0.25 hard gate at the point estimate, and no remediation is named
   for A2. Before the freeze, either decide on the CI as Tier B does or name a remedy.
7. **Placebo flip pool.** If "judge-contested keeps the UF label in every arm" is read literally, random and
   length-matched flips could draw only from reversed ∪ confirmed pairs, and about half of those are reversals.
   - *Proposed:* placebos draw from all non-tie pairs; panel-based arms never flip contested pairs.
8. **The discard arm.** Choose between the full-data triple in the practice block and a matched-N H20 arm that drops
   the k reversals (which changes N, or changes composition through refill pairs).
9. **Holm family.** Decide which contrasts are primary under the fix vs keep vs discard headline.
10. **K3 rule.** Keep the 8% line, or switch to a yield rule from R-flip30 and the MDE. Experiment 1 forecasts a pass
    either way.
11. **J3 pin.** Accept the Llama-3.3 licence on Hugging Face to pin the tokenizer and template; token counts
    currently use a Llama-3.1 proxy. The alternative is a different J3 with its own evidence.
    - The dry run's byte bound exceeds 12,288 for 178 of 42,474 census requests. A tokenizer count decides between
      Novita and CoreWeave (+$98).
12. **Evaluator route.** Gemini API directly, or OpenRouter `google-ai-studio/flex`. Flex costs about 5.5% more and
    needs three checks: the model version, a non-training endpoint, and minimal thinking.
13. **Optional gpt-4-0613 check** (≈ $24). It must be submitted by about Oct 20.
14. **Circularity gradient** (J1-only vs J2-only reversals): course paper, or workshop only.
15. **B5:** demote to descriptive. Under unanimity, disagreement shrinks k but adds no errors.
16. **GPU host** for Experiment 2, needed by Oct 16: GCP is preferred, with RunPod, Lambda or Vast as fallbacks.
17. **Author audit.** Approve the design in `docs/protocol.md` §6 (draft v2), and ask the course staff about IRB
    review before any labelling.
18. **Length as a second question.** Adopt the length workstream (§3.6) and the 12 length runs (§4, contrasts L1–L3
    in §7), and name an owner. The runs add about $60–70 of GPU [estimate].
19. **More datasets for the length charts.** Download SHP, OpenAssistant, WebGPT and Chatbot Arena (public, pinned,
    CPU only), or stay with UltraFeedback and HelpSteer3.
