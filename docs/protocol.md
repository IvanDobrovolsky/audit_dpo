# Judge-panel protocol (v2.0, 2026-11-22)

This is how Audit DPO (pre-analysis plan, PAP §3.3) labels pairs. Where this file and the PAP differ, the PAP wins.
Items the PAP does not contain are marked *added after the plan*. Every constant (pins, hashes, seeds) lives in
`dpoaudit/constants.yaml`. The longer drafts (v1.1, v1.2) are archived in the git-ignored
`runs/archive-docs-2026-11-22/`.

Labels: **[verified]** recomputed from raw data or read in the source; **[agent-reported]** not yet re-checked.

## 1. What the PAP commits to (§3.3)

- Three judges, one per provider: Claude, Llama and Gemini.
- A rubric-free pairwise prompt that "simply asks which response better answers the user prompt x".
- A label is flipped only when all three judges agree. Pairs the judges disagree on are *contested* and keep their
  label.
- For Q1: count reversed, confirmed and contested pairs among the dropped pairs, and compare with the easiest pairs.
- The three authors label 100 pairs; agreement is Fleiss' κ.
- About $80 of judge API spend (§3.5.2).

## 2. Data

- UltraFeedback-binarized `train_prefs` and Selective DPO's released Qwen2.5-7B `learning_order`, at the pins in
  `dpoaudit/constants.yaml` (SHA-256 checked on load).
- 61,135 rows; the 22 rows of 11 duplicated prompt_ids are dropped; the selector join gives **N = 60,679**
  [verified]. Sort by (learning_order, prompt_id), higher = harder.
- **H50** = the hardest 30,339 pairs (the half Selective DPO drops). **E20** = the easiest 12,135 pairs (the Q1
  comparison). **H20** = the hardest 12,135 [verified].
- **Census** = H50 ∪ E20 = **42,474 pairs** [verified].
- **Score ties** (score_chosen = score_rejected; 16.6% of H50) are judged and reported but never flipped: the tie's
  direction is arbitrary, so there is no label to fix. *Added after the plan.*
- Samples are drawn by hash, never by RNG: rank by sha256(SEED | purpose | key) and take the first n.

## 3. Judges

Chosen by the team on 2026-11-10 after Stage 1a (§8). All routes go through OpenRouter, one pinned endpoint per
judge, zero data retention, no fallbacks.

| Judge | Model | Endpoint | Price per M tokens (in / out) |
|---|---|---|---|
| Claude | `anthropic/claude-haiku-5.5` (20261007) | amazon-bedrock | $0.10 / $0.50 |
| Gemini | `google/gemini-3.1-flash-lite` (20260507) | google-vertex/global | $0.25 / $1.50 |
| Llama | `meta-llama/llama-3.3-70b-instruct` | akashml/fp8 | $0.20 / $0.52 |

- Temperature 0 and thinking off, or at the lowest setting where it can't be switched off (Gemini: "minimal").
- **Logged deviations:** the Claude endpoints accept no temperature parameter, so none is sent; Llama runs at fp8
  because no 16-bit endpoint is left at the plan's price.
- Llama 4 Scout was the other Llama candidate. It was dropped because it followed the answer slot on 42% of
  RewardBench 2 pairs (gate: ≤ 25%).
- **Not used as judges:** OpenAI models (GPT-4 wrote the UF labels, so it would veto exactly the reversals we look
  for), Qwen (the selector and policy family), and models trained on UF or HelpSteer3.

## 4. The prompt

- Frozen 2026-11-09: `experiment_01_judge_panel/prompts/panel_v2.0/pairwise_main.txt` with `system.txt`; hashes in
  `dpoaudit/constants.yaml` (`panel_prompts`).
- Rubric-free: "Which response better answers the instruction? Answer with the single letter A or B and nothing
  else." The rules say the order is arbitrary and length should not count.
- Judges see only the prompt and the two responses: no scores, model names, ids or dataset names.
- **Both orders** (*added after the plan*): every pair is sent twice, with the UF-chosen answer first and then
  second. This cancels position bias.
- Forced A/B, at most 16 output tokens (256 for Gemini, whose thinking can't be turned fully off). No content
  retries: a missing or unparseable verdict is coded X.

## 5. Panel rule and Q1

Each judge's two orders combine into one code: **C** both prefer UF-chosen, **R** both prefer UF-rejected, **S** the
orders disagree, **X** missing.

| Stratum | Rule | Training data (Audit DPO) | Q1 reading |
|---|---|---|---|
| Reversed | all three judges R (6 of 6 verdicts), non-tie | label flipped | mislabeled |
| Confirmed | all three judges C | kept | actually hard |
| Contested | anything else with no X | kept | contested |
| Missing | any X | kept | bounds reported |
| Score tie | UF scores equal | kept, never flipped | reported separately |

- No 2-of-3 flips, and the rule is never relaxed after seeing UF data.
- **Q1:** shares of each stratum in H50 and in E20, with Wilson 95% CIs, and the difference in reversal rates
  (Newcombe CI). The PPI estimate (§6.4) is reported alongside.

## 6. Agreement and aggregation (CS329H Lectures 14 and 16)

### 6.1 Why unanimity, not majority

- **Unambiguous choice** (Lecture 14, `bernheim2009beyond`): treat each judge × order as a *frame* and act only
  where every frame agrees. "Frames don't get averaged — they get a veto." Pairs the frames disagree on are
  incomparable: our contested stratum.
- **Social choice** (Lecture 16): for a yes/no outcome, majority rule can't be manipulated, but it lets two judges
  flip a label over the third. Our rule has the same shape as the lecture's generalized median with every phantom
  at the status quo: the outcome moves off "keep the label" only if *every* report says "flip". One biased judge can
  block a flip but can't cause one.
- **Correlated judges:** unanimity only helps if judges make different mistakes. Stage 1a measured error
  correlation on RewardBench 2 at φ 0.20–0.32 between our three judges [verified, `results/stage1_summary.md`]. So
  three judges are worth fewer than three independent ones, and shared biases (length above all) still get through.
  The author audit is the check.
- **Majority (2 of 3)** is reported only as a sensitivity count, never used to flip.

### 6.2 Measuring agreement

- **Raw agreement is inflated.** Two raters who each say "A" 80% of the time, independently of the content, agree
  68% of the time. Always report a chance-corrected measure next to it (Lecture 14).
- **Krippendorff's α** (`krippendorff2004content`) is the share of score variation explained by the item rather
  than by the frame (rater, run, order). It handles missing labels. Thresholds: **α ≥ 0.80 to rely on the data,
  α ≥ 0.667 for tentative conclusions only.**
- **Fleiss' κ** (`fleiss1971measuring`) is the PAP's measure for the three authors. It needs every rater on every
  item, so items with a *can't judge* are left out of κ and kept in α.
- **Gwet's AC1** is reported as a check: CS 321M Lecture 7 (p. 54) lists it as often better than κ for three or more
  raters, and κ is distorted when one label dominates (p. 56) (`gwet2008computing`).
- Low agreement is costly: under random flips, κ = (1 − 2p)², and the labels needed scale like 1/κ.

### 6.3 Do the judges measure what the authors measure? (reliability chain)

1. α_j: each judge against its own re-run, with the order swapped.
2. α_h: the three authors against each other, on the audit pairs.
3. r_hj: judge–author correlation on the same pairs.
4. Disattenuated correlation **ρ_T = r_hj / √(α_h · α_j)** (Spearman 1904). ρ_T near 1 means the judge measures the
   same thing as the authors, only more noisily, so more labels help. ρ_T clearly below 1 means it also measures
   something else, so more labels won't help.

This assumes judge and author errors are unrelated given the pair, which holds because the authors label blind.
Reliability shows that two frames read the *same* thing, not that it is the *right* thing (validity).

### 6.4 Estimating Q1 without trusting the panel (prediction-powered inference)

- PPI (`angelopoulos2023prediction`): the panel's mislabeled share over all of H50, corrected by the panel–author gap
  measured on the audited pairs. The confidence interval does not assume the panel is right.
- The audit oversamples by panel verdict, so items are weighted by inverse inclusion probability (active PPI,
  `zrnic2024active`).
- The audit's random part (§7) re-checks the finding directly on human labels, with no assumptions (Lecture 14: "If
  it holds on the humans, it holds for your estimand").

### 6.5 Length and other judge biases

- Known biases: position, verbosity, self-preference, assertiveness (`zheng2023judging`, `panickssery2024llm`).
- "Partialling out is correlational" (Lecture 14): controlling for length in a regression can subtract real quality.
  The causal check is a rewrite: pad one answer with content-free text and see whether verdicts move. Stage 1a did
  this: verdicts switched to the padded worse answer in 0–1.2% of cases [verified].
- Report the share of reversals where UF-rejected is longer; Experiment 1 found 82% (40 of 49) [verified]. Q3's
  length controls carry the training-side question.
- **Wording:** say *panel-reversed*, not *labeller error*, unless the author audit agrees (§7).

### 6.6 Why dropping pairs matters beyond noise

Lecture 16 (`shirali2025direct`): with mixed rater preferences, DPO's learned ranking
follows the Borda count over the pairs in the data, so it depends on *which* pairs are kept. Dropping half the pairs
(Selective DPO) or flipping some (Audit DPO) changes the target, not just the noise. This is useful context for
reading Q2.

## 7. Author audit (PAP §3.3)

- **Size:** 100 pairs, and all three authors label every pair (Fleiss' κ needs that). A few hours each; no
  crowdworkers.
- **Sample:** drawn by hash from the census after it runs. About 40 are a plain random sample of H50 (the
  assumption-free check in §6.4); the rest are stratified by panel verdict (reversed, confirmed, contested, plus
  easy anchors). *Exact split to set before labelling.* Experiment 1 and calibration items are excluded.
- **Blind:** all three authors finish labelling before anyone looks at census results (course-staff advice, Ed
  2026-11-08). The list shows only an opaque id, the prompt and the two responses as raw text, with a random A/B
  order per author. No AI assistance while labelling.
- **Task:** the judges' question, verbatim. Answer *A better*, *B better*, *about equal* (with a forced lean) or
  *can't judge* (with a reason).
- **Aggregation:** majority of the authors' labels; *can't judge* is set aside.
- **Reported:** Fleiss' κ, Krippendorff's α and AC1 (§6.2); how often the authors side with the panel on reversed
  pairs, including where the panel chose the shorter answer; the reliability chain (§6.3); PPI for Q1 (§6.4).
- **Wording rule:** *labeller error* only if the lower 95% bound of the authors' agreement with the panel on
  reversed pairs is above 0.5. Otherwise *panel-reversed*.
- **Before starting:** ask the course staff whether IRB review is needed, and log the audit in
  `docs/ai-use-log.md`.

## 8. Calibration record (Stage 1a, 2026-11-10)

*Added after the plan.* A known-answer check of the judges before the paid census: RewardBench 2 (200 pairs) and
HelpSteer3 near-ties (150), both orders, plus ties and the padding probe. It cost $0.87, with 0.8% invalid outputs
[verified]. Full table: `experiment_01_judge_panel/results/stage1_summary.md`.

| Judge | RewardBench 2 accuracy | HelpSteer3 near-ties | Follows the answer slot |
|---|---|---|---|
| Claude | 84% | 61% | 17% |
| Gemini | 86% | 62% | 14% |
| Llama 3.3 | 79% | 63% | 23% |
| Llama 4 Scout (dropped) | 73% | 62% | 42% |

- On HelpSteer3 near-ties all judges are below the 65% bar we set. Near-ties are hard for any rater, so this
  doesn't block the census, but it is why the wording rule in §6.5 and §7 applies.
- The panel's manufactured-unanimity rate on true ties is 12% [7, 20].
- No further calibration stages are planned: the retest and rewording rounds are not in the PAP. Re-add them only
  on a team decision.

## 9. Running the census

- **Size:** 42,474 pairs × 2 orders = 84,948 calls per judge.
- **Cost** [estimated from list prices]: Claude ≈ $14, Gemini ≈ $34 (plus thought tokens), Llama ≈ $27; ≈ $80 with
  OpenRouter's 5.5% fee.
- **Runner:** `experiment_01_judge_panel/calibrate_panel.py` and `dpoaudit/openrouter.py`. Every call is pinned,
  logged raw (request, response, usage, provider returned) and charged to a ledger that stops before the cap. A paid
  run needs an approval file, a hard cap and the team's go-ahead; `runs/KILL` stops it.
- **Keys:** read from `/etc/secrets/` at run time; never printed, logged or written to files.
- **Credit:** about $5.23 left on OpenRouter after Stage 1a. Top up before the census.

## 10. Open decisions

1. Census cap and OpenRouter top-up (team go-ahead).
2. Audit split (random vs stratified) and its schedule; the IRB question to the course staff.
3. Audit DPO training set: all pairs with the H50 reversals flipped (the repo's reading of the PAP), or another
   reading.
4. Benchmark judge for AlpacaEval, Arena-Hard and MT-Bench: must not be a panel model, and its cost is not in the
   PAP budget.
