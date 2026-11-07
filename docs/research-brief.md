# Research brief

**Are Hard Examples Hard or Mislabeled? A Label-Swap Test of Discarded Pairs in Direct Preference Optimization**
(working title; final wording is the authors'). The submitted pre-analysis plan is titled "Are Hard Examples Hard or
Mislabeled? An Analysis of Discarded Pairs in Direct Preference Optimization".

- **Authors:** Ivan Dobrovolskyi, Keshav Shivam and Wen Han Mei.
- **Deliverables:** Stanford CS329H pre-analysis plan (PAP) due 2026-11-04; paper and code due 2026-12-03; ICLR 2027
  workshop paper (deadline about 2027-02-01).
- **Status (2026-11-06):** Experiment 1 (judge panel) is done (2026-10-04). The team submitted the pre-analysis plan
  on 2026-11-04; it is the registration, and where this brief describes an older design the plan wins. Judge checks,
  the full panel and training are next. No training has run yet.

These are planning notes; the authors write the paper text. Labels: **[verified]** means recomputed from raw data or
read in the source paper. **[agent-reported]** means not yet re-checked, so re-check it before it goes in the paper.
Experiment 1 numbers come straight from `results/`.

---

## 1. The question

DPO trains a model on pairs of answers labelled "this one is better." Selective DPO (Gao et al. 2025) ranks
UltraFeedback (UF) pairs by how hard a reference model finds them and discards the hardest half, because training
on them hurts. Its main text says "label noise is not the primary cause". Its appendix says "The most difficult
examples are likely mislabeled" [verified]. Its test that flips the hardest examples themselves used
Argilla-dpo-mix-7k on Mistral-7B (Fig. 4a). On UF it ran only a label-flipping baseline (Wang et al. 2024a) on
samples "identified as difficult and potentially mislabeled": AlpacaEval 2 LC moved from 15.1 to 15.4 (Mistral) and
from 18.2 to 19.1 (Llama), and the paper calls the gains "only marginal" (Table 1) [verified 2026-10-19]. Neither test
used independent judges or random and length-matched controls.

So which is it? If the discarded pairs are mostly wrong labels, they should be fixed, not thrown away. If they are
mostly hard, then discarding them (or keeping them) is the right call.

**The research questions, as submitted on 2026-11-04:**
- **Q1:** How many of the dropped pairs are mislabeled, how many are contested between different preferences, and how
  many are actually hard?
- **Q2:** Does fixing the mislabeled pairs give a better model than dropping them (Selective DPO) or keeping them
  (DPO)?
- **Q3:** How much of the ranking, and of the gain, comes from response length?

**Concept vs measure.** Selective DPO's concept of "too hard" is a pair "exceeding the model's capacity"; its measure
is a high held-out DPO validation loss against the given label (top τ-quantile, Definition 3.1, Eq. 3) [verified].
Because the loss is computed against the label, it also rises when the label is unreliable: a tie, a close call, or
a wrong label. The study asks how much of the measured difficulty is label unreliability, and whether fixing those
labels changes what DPO learns. Course-staff feedback (2026-10-12) asked for this point to be explicit and for a
better way to filter hard pairs; §3.6 has the first evidence and §5 the proposal.

**The test (submitted plan).** A panel of three judges from different providers (Claude, Llama and Gemini) reads
each pair with a rubric-free prompt that asks which response better answers the prompt. A label is flipped only
when all three judges agree it is wrong; pairs the judges split on are "contested" and keep their label. Training
on these fixed labels is **Audit DPO** (**fix**). It is compared with plain DPO (**keep**) and Selective DPO
(**discard**). For Q3, three length controls are trained: Rand-50 (a random half), Len-50 (a random half matched to
Selective DPO's kept half on length) and Easy-Len-50 (the easiest half inside each length decile). The authors
label 100 pairs and report Fleiss' κ as a check on the panel.

Before the plan, the design also had random and length-matched flips of the same number of pairs as placebo
controls, with every effect reported net of them. The submitted plan does not include them; they are optional
workshop arms, not commitments.

### Three real pairs from the discarded end

All three are in the hardest 4.7% of Selective DPO's released Qwen2.5-7B ordering, so they are in H20 and in the
half that Selective DPO drops [verified]. The last column is our reading, not a panel verdict: none of the three
was in the Experiment 1 sample.

| Case | Prompt | UF-chosen (score) | UF-rejected (score) | Reading |
|---|---|---|---|---|
| **Tie** (auction) | "can you give me a few name for an auction house that would be more appeal to social media" | Crypto names: "NFT Palace", "Rarementia", "Rarety.com" … (8.5) | Social-media names: "BidBuzz", "GavelGram", "InstaAuctioneer" … (8.5) | The scores are equal, so the label's direction is arbitrary. The rejected list fits the request better. Score ties are never flipped. |
| **Reversal** (waterfall) | NLI: does "A hiker walking near a waterfall" entail "The hiker is drinking from the waterfall"? | "No, it is not possible to conclude…" (mixes two options), then an unrelated follow-up question (8.0) | "Walking near a waterfall does not necessarily mean the hiker is drinking from it. The answer is it is not possible to tell." (7.0) | The rejected answer is correct and uses the requested format. This looks like a labeller error and is a candidate for a flip. |
| **Close call** (boat) | Give a hypernym for "boat" | "Answer: vehicle / Confidence: 80%" plus filler (8.5) | "Hypernym: vessel" (7.0) | Both are valid hypernyms, so the pair is hard. Judges should split or confirm it, not reverse it. |

The panel sorts every hard pair into one of these bins. Experiment 2 then trains DPO on the fixed (Audit DPO), kept
(DPO) and discarded (Selective DPO) versions.

## 2. The gap

How the submitted plan positions the work (§2 of the plan, verbatim): "Instead of dropping data or tweaking the loss
function, we propose auditing the underlying dataset itself, as earlier label-cleaning work did [21, 22], but only
for the pairs Selective DPO drops, using an LLM jury of models from diverse providers. This filters unanimous
labeling errors from legitimately contested pairs [23]." On length it says "we propose an investigation on how
controlling for completion length impacts DPO, which, to the authors' knowledge, no earlier DPO data-selection work
attempts." References 21–23 are `yeh2024reliable`, `yeh2025clean` and `zhang2025diverging`.

Earlier gap sentence, drafted before the plan; it assumes the placebo arms, which the submitted plan dropped:

> "To our knowledge, no prior work holds a published difficulty-selected set of preference pairs fixed and changes
> only the labels of the pairs an independent judge panel reverses, compares that targeted swap with the same
> number of random and length-matched flips on the same pairs, and trains DPO on each version to estimate how much
> of the easy-over-hard gap label errors explain."

The earlier sentence survived a blind arXiv search, Gemini Deep Research, Elicit, the NeurIPS 2026 workshop lists, the
EMNLP 2026 titles and about 110 papers citing Selective DPO. Those searches are [agent-reported]. Re-sweep before
Nov 4 and again before Feb 1, covering ICLR 2027 submissions (out mid-November), unposted NeurIPS 2026 workshop
papers, EMNLP 2026 full texts, Wibisono et al.'s camera-ready and Selective DPO's ICML reviews. Keep a weekly arXiv alert, and watch Wibisono, Gao,
Lv, Yeh and Zhao/Li.

**Words to avoid:**
- "first flip test on UF", "first random-relabel control", "first to flip rather than drop", "first fix-vs-drop
  comparison" and an unscoped "first placebo-controlled flip".
- "new theory" for Prop. 2.
- "flip-all does nothing". Say "a flip-all null cannot measure the noise share".
- "small-margin pairs are noise". Say "labeller error", and say it only once the human near-tie gate (B2) passes.

**Already done elsewhere: cite it, don't claim it**

| Sub-claim | Prior work |
|---|---|
| The easy-vs-hard dispute is a measurement artifact | Wibisono et al. (NeurIPS 2026); Huang et al. (ICML 2025) [verified] |
| Flip all model-flagged hard-like pairs on UF, then train DPO | Self-Curation, NAACL 2025 [verified] |
| Targeted vs random relabelling under DPO | RLTHF, ICML 2025; Probe-Based Attribution [verified] |
| Judge flags, then flips, against a random placebo (outside preference data) | Nahum et al., EMNLP 2025 [verified] |
| The algebra behind Prop. 2 | Natarajan et al. 2013; van Rooyen et al. 2015; Raykar & Yu 2012; Menon et al. 2015; Beigman Klebanov & Beigman 2009 |
| 12.1% of UF-binarized pairs are score ties | Guo et al., *TODO: Enhancing LLM Alignment with Ternary Preferences* (ICLR 2025), Table 6 [verified] |
| Rewriting bad rows beats deleting them (SFT, not preference pairs) | Epifano 2026 [verified] |
| Whole-dataset cleaning: removing beats flipping | PrefCleanBench [agent-reported] |
| Sort disputed preference labels into mistakes, subjective pairs and both-bad pairs; flip the mistakes, remove the both-bad pairs (human-labelled HH, reward-model disputes, no difficulty selector, no placebo) | Yeh et al. 2024 v1 (ICLR 2025 submission, withdrawn) [verified 2026-10-30] |
| Flag invalid items from many models' response patterns (a wrong answer key correlates negatively with ability), then expert review; evaluation benchmarks only | Truong et al. 2025, *Fantastic Bugs* (Koyejo's group) [verified] |

**Predictable, so present these as replications or checks:**
- Easy beats hard at matched N (C1).
- H20 holds more reversals than E20. By construction, H20 is the set of pairs the selector gets wrong.
- Flip-all and random flips are near-null when label accuracy on the hard set is near ½ (Prop. 2).
- Panel flips beat random flips in sign.

**Why the answer is not predictable** (novelty round 3, 2026-09-30):
- **The size of F.** To first order, F ≈ 2r(2p−1)/(s_E − s_H), with r the reversal share, p the panel precision and
  s = 2a − 1 for a slice with label accuracy a. Over plausible values (r 8–25%, p 0.6–0.9, a_H 0.5–0.6, a_E
  0.8–0.9), F runs from 0.04 to 1.0, and most cells are below 0.5 [arithmetic re-checked].
- **Self-Curation on UF** (`lee2025preference`, GPT-4 judge, full data = 100, one run): flagged pairs 54, the same
  pairs all flipped 58, matched consistent pairs 92, so the implied F_flipall ≈ 0.11. On HH-RLHF the flip hurt
  (104 → 66) [verified].
- **Probe-Based Attribution** (`xiao2026probebased`): at 12k pairs, random switches beat the probe, 5.16 vs 6.33.
  This is one more reason to report effects net of the placebos.
- **Cleaning natural noise** usually gains little (AUM 24.2 → 24.4, `pleiss2020identifying`; RLHN about +1,
  `thakur2025hard`), but RocketQA reverses the sign (33.32 → 26.03 → 36.38, `qu2021rocketqa`) [agent-reported].
- **How H20 splits into reversed and ambiguous pairs.** PLC-DPO's self-flip weight predicts reward-model
  disagreement (AUROC 0.779), and independent reward models disagree with UF on 22.9–27% of random pairs
  [agent-reported]. 22% of H20 are score ties [verified].

**The open questions are the result.** §5 lists them.

## 3. Experiment 1 (judge panel), run 2026-10-04

**Setup.** This was the Experiment 1 design. The submitted plan changed the production panel to Claude, Llama and
Gemini judges and made the primary prompt rubric-free (see §1).
- **Judges and orders:** three judges, each judging every pair in both orders: J1 Mistral-Small-3.2-24B, J2 Claude
  Haiku 4.5 and J3 Llama-3.3-70B (pins in `docs/plan.md` §3.2). Decoding was forced A/B at temperature 0 with at
  most 16 tokens.
- **Prompt:** a frozen, label-blind template (`experiment_01_judge_panel/prompts/uf4_pairwise_v1.0/`).
- **Sample:** hash-sampled sets of 199 H20 and 197 E20 non-tie UF pairs, plus 121 RewardBench 2 (RB2) Focus and
  Math items.
- **Freeze:** the protocol, template and sample were hashed before the first paid call
  (`experiment_01_judge_panel/results/freeze_record.json`).
- **Cost:** $1.72 for the panel and $1.98 for the cross-check.

It was an instrument test under the draft protocol's thresholds, not a confirmatory run. **Deviations:**
- J2 was called through OpenRouter, pinned to Anthropic, instead of through Anthropic Message Batches.
- Deferred to the judge-panel calibration: the HelpSteer3 human near-tie battery, the ties battery, the UF
  score-tie strata, the pointwise arm, the retest at least 24 h later, the controls, the GLM alternate and the
  evaluator.

### 3.1 Panel strata (6/6 unanimity rule, `docs/plan.md` §3.3)

| Stratum | H20 non-tie (n = 199) | E20 non-tie (n = 197) |
|---|---|---|
| **Reversed** (all 6 verdicts prefer UF-rejected) | **49: 24.6% [19.2, 31.1]** | **0: 0% [0, 1.9]** |
| Confirmed (all 6 prefer UF-chosen) | 46: 23.1% [17.8, 29.4] | 154: 78.2% [71.9, 83.4] |
| Judge-contested: a judge's two orders disagree | 93 (46.7%) | 38 (19.3%) |
| Judge-contested: judges disagree | 7 | 4 |
| Missing | 4 | 1 |

**D = Reversed(H20) − Reversed(E20) = 24.6 pp [18.8, 31.1]** (Wilson 95% CIs; Newcombe interval for D).

### 3.2 Per-judge checks

| Check (draft gate) | J1 | J2 | J3 | Reading |
|---|---|---|---|---|
| RB2: correct in both orders (≥ 0.65 on the CI) | 70.2% [61.6, 77.7] | 72.9% [64.2, 80.1] | 72.7% [64.2, 79.9] | Undetermined: every CI straddles 0.65 |
| Position following on RB2 (≤ 0.25) | 25.6% [18.7, 34.1] | 22.0% [15.5, 30.3] | 22.3% [15.8, 30.5] | J1 is just over the line |
| Position following on E20 | 4.6% | 8.1% | 11.7% | Pass |
| Valid outputs (of completed calls) | 100% | 99.7% | 99.5% | Pass |
| Same-day rerun, same answer (≥ 0.95) | 100% (100/100) | 99% (95/96) | 96% (96/100) | Pass. The registered retest needs a gap of at least 24 h |
| Chooses the longer answer on RB2 | 36.8% | 41.0% | 33.5% | See §3.4 |
| Chooses the longer answer on UF H20 | 63.8% | 68.1% | 70.8% | |

On the same-day rerun, 23 of the 25 retested reversals came back 6/6 again [verified 2026-10-05, from the raw file].

### 3.3 Cross-check by four other models (both orders, same template)

| Model | Also reverses the panel's reversals | Keeps the GPT-4 label | Agrees on panel-Confirmed pairs |
|---|---|---|---|
| Claude Sonnet 5 | 89% (41/46) | 0% | 91% (42/46) |
| GPT-4.1 (the labeller's family) | 82% (37/45) | 2% (1/45) | 91% (40/44) |
| Gemini 3.1 Flash-Lite | 80% (36/45) | 9% | 84% (41/49) |
| GLM-4.5-Air | 94% (46/49) | 0% | 90% (46/51) |

**84% [71, 91] of the 49 reversals (41/49) are reversed by at least 3 of the 4 other models, GPT-4.1 included.**
This is not independent confirmation. Sonnet 5 shares a family with J2, Gemini with the evaluator, and GLM is J3's
backup, and all four may share the panel's length preference.

### 3.4 Length

- **82% (40/49, [68.6, 90.0]) of the reversals favour the longer response**, against a base rate of 48.2% in the
  H20 sample. Among the 41 reversals that ≥ 3 other models confirm, the share is 80% (33/41).
- The judges chose the longer answer only **34–41% of the time on RB2**, so they do not simply default to length.
  But in these RB2 items the correct answer is the longer one only 29% of the time (35/121) [verified 2026-10-05].
  So 34–41% is about what accuracy alone predicts, and RB2 is not a clean test of length bias.

### 3.5 What Experiment 1 does and does not show

- **Shows:**
  - The instrument runs: outputs are valid, verdicts reproduce at temperature 0, and it is cheap.
  - Unanimous reversals are common in H20 and absent in E20.
  - Other model families, including the labeller's, mostly agree with the reversals.
  - **K3 passes comfortably**: the non-tie reversal rate is 24.6% against a threshold of 10.28%. If the full panel
    matches, about 19% of all H20 pairs (24.6% × 77.8% non-tie), roughly 2,300 pairs, would be reversed [forecast].
- **Does not show that reversals are labeller errors:**
  - Human near-tie accuracy (gate B2) is not measured yet.
  - Forced choice may manufacture unanimity on true ties (the ties battery has not run).
  - Almost half of H20 is order-inconsistent.
  - The length lean is strong. **K4b (reversals with a longer UF-rejected answer ≤ 75%) fails on the point
    estimate (81.6%), but its CI spans 0.75.** It is decided on the full panel. The H-lenflip arm was the guard in
    training; the submitted plan has no placebo flip arms, so the length controls Rand-50, Len-50 and Easy-Len-50
    now carry the length question.
- **Overlap with the calibration sample:** Experiment 1's UF items are the calibration sample's UF items (same hash
  purposes in `dpoaudit/constants.yaml`). UF outcomes have therefore been seen. The paper must say so (the
  submitted plan does not), and every remediation decision must rest on calibration data only.

### 3.6 Follow-up: what the difficulty score measures (2026-10-12, exploratory)

From `experiment_01_judge_panel/results/loss_vs_panel.md` [verified: blind re-implementation matched every number]. H20 non-tie pairs, n = 195:
- Panel reversals rise with the Qwen2.5-7B loss, 14% → 23% → 38% by tertile (trend p = 0.001); confirmations fall,
  32% → 8%. The odds ratio per SD of loss is 1.74 [1.23, 2.46] with length controlled and 1.50 [1.07, 2.10] with the
  UF score gap controlled. Same direction for all four released orderings (weak for Mistral); not caused by
  same-family judges.
- Reversals concentrate where GPT-4's own scores were close (median gap 1.0 vs 2.5 for confirmed). Across the full
  frame, exact score ties rise from 6% to 26% across loss deciles.
- **Wording:** "the loss ranking's top is enriched for unreliable labels" is supported. "The loss measures label
  disagreement rather than difficulty" and "the loss is blind to ambiguity" are not: the judge-inconsistency proxy
  is mostly position bias. In the review's joint model with the UF gap and style covariates, the Qwen binary
  reversal effect loses significance (OR 1.30 [0.91, 1.87]; overfit-prone, about 6 events per covariate), while
  the graded panel score stays significant [agent-reported].

### 3.7 What Selective DPO's own peer review said (ICML 2025, read 2026-10-21)

Source: the paper's OpenReview forum (https://openreview.net/forum?id=qut63YypaD), pulled through the public
`notes/search` API. We have the 4 reviews, the decision and 2 reviewer–author exchanges. The authors' main rebuttals
were not reachable by script. The raw notes are in the git-ignored `runs/selective-dpo-openreview-2026-10-21/`.
Quotes below are copied by machine from the API text and from arXiv HTML v2 [verified].

- **Outcome.** Accept (poster). Overall recommendations were 3, 4, 2 and 3 on ICML's 1–5 scale.
- **Reach (2026-10-21).**
  - Semantic Scholar: 46 citations, 9 of them marked "influential".
  - OpenAlex shows 1 citation, and Google Scholar's main record could not be retrieved, so these are rough.
  - The code repo has 48 GitHub stars.
  - Several 2025–26 data-selection papers use it as a baseline, among them AlignDiff, PLC-DPO and "Small-Margin
    Preferences Still Matter".
- **A reviewer made our argument.** Reviewer TgH4 on the flip test (Fig. 4a): "Label flipping (Figure 4) cannot
  fully support the claim on data error. It is possible that the "difficult" problem contains more mislabeled data,
  let's say 30%, and flipping causes the mislabeled data to be 70%. Therefore, the performance drop after flipping
  will be expected." This is Prop. 2 in plain words. Experiment 1's 24.6% H20 reversal rate is a measured value for
  his "30%". The final version keeps Fig. 4a as it was ("flipping the last 40% examples with higher validation
  loss") and adds a separate label-flipping baseline to Table 1 (the 15.1 → 15.4 row).
- **The acceptance leaned on the claim we test.** The decision: "The notion of difficulty here is related to the
  model capacity, rather than noise or other causes." Reviewer Utw6 counted it as a strength that the authors "make
  an effort to rule out issues like labeling errors as alternative causes for why removing difficult examples helps".
- **Length was asked about.** TgH4 asked: "The DPO validation loss may have length bias. Does the data selection
  strategy based on validation loss has a length bias too?" The paper's Appendix E.1 (unchanged from v1 to v2) says
  response length and reward margin "exhibit no significant variation across these levels" (easy, medium and hard
  thirds by validation loss), "indicating their limited effectiveness as proxies for difficulty".
- **Our recompute disagrees.** It uses the released orderings, cut into the same three equal thirds. Median length
  of the chosen answer, in characters [verified, computed 2026-10-21]:

  | Third | Qwen2.5-7B ordering | Mistral ordering |
  |---|---|---|
  | Easy | 1,940 | 1,567 |
  | Medium | 414 | 623 |
  | Hard | 842 | 955 |

  Median chosen-minus-rejected length (Qwen ordering) is 380, −1 and 9 characters. The relation is U-shaped
  (§3.4), so a test of "longer means harder" misses it.
- **Caveats.**
  - The appendix text is more hedged than its caption. It says "Difficult examples tend to have longer responses
    and larger negative reward margins. However, these trends are not statistically significant, as evidenced by
    substantial overlaps in the distributions".
  - Fig. 10 does not say which dataset or reference model it uses. Their case studies (App. F) use
    Argilla-dpo-mix-7k with Mistral-7B.
  - Match that setup before claiming a contradiction.
- **Other reviewer points we can use:**
  - Utw6 asked for ground-truth benchmarks such as MMLU instead of LLM-judged win rates, the same point as the
    lecture's "vague success test".
  - La1n and TgH4 asked for simple selection baselines (completion length, perplexity gap, reward margin). The
    authors added CHES, a GPT-4 reward-margin filter and a perplexity filter, and Selective DPO beat all three.
  - 4NoX asked whether a pair's "learned" status flips across epochs and pointed to Dataset Cartography
    (Swayamdipta et al. 2020): an adjacent training-dynamics literature to cite.

### 3.8 Is "hard" partly the labelling procedure? (2026-10-27, exploratory)

The question came from Ivan after an alignment lecture: the labels, and so the hard pairs, may reflect how GPT-4 was
asked to grade rather than overall quality. Raw files are in the git-ignored `runs/rubric-literalism-2026-10-27/`.

- **Two GPT-4 procedures.** UF has two gradings:
  - side-by-side aspect ratings (helpfulness, honesty, instruction following, truthfulness);
  - a per-response critique `overall_score`, which is the UF-b label.

  The critique prompt appends each completion's generation instruction as "Note: …"; the aspect prompt does not
  (`src/data_annotation/annotate_critique.py` line 75 vs `annotate_preference.py`, OpenBMB/UltraFeedback at
  bf80fd46) [verified]. UF-b drops that instruction, and so do our judges.
- **The label goes against GPT-4's own aspect mean** in 4.9% of E20 non-tie pairs and 37.6% of H20 non-tie pairs
  [verified, recomputed].
- **Panel reversals follow that split** (H20 sample):
  - 37/72 = 51.4% when the aspect mean favours UF-rejected;
  - 6/93 = 6.5% when it favours UF-chosen;
  - 6/34 = 17.6% when the aspect means are equal.

  [verified, recomputed]
- **Labeller noise.** Of 1,675 (instruction, response) texts graded more than once, 26.5% got the same
  `overall_score`; with the same generation instruction, 28.4% [verified]. The noise is about as large as a typical
  H20 score gap.
- **Caveat: our judge prompt restates UF's four aspects and names "Confidence: 80%" as an honesty signal**
  (`experiment_01_judge_panel/prompts/uf4_pairwise_v1.0/user_pairwise.txt`). Panel reversals may therefore be "the aspect rubric beats the
  overall score", not label errors; the current data cannot tell them apart. "Rubric literalism" as such is not
  shown. Argilla already re-binarized UF by the aspect mean, so that relabelling is prior art.
- **Submitted plan (2026-11-04):** the primary judge prompt is now rubric-free; the plan says it "simply asks which
  response better answers the user prompt x". The rubric prompt may stay as a secondary comparison. The plan checks
  the panel with an author audit of 100 pairs (Fleiss' κ). The aspect-mean relabel arm is not in the plan.
- **Test (proposed before the plan; needs the team's go-ahead, about $1.30, hard cap $4):** re-judge the same 396 Experiment 1 items
  with a rubric-free prompt ("which response better serves the user?"). Optionally run a second arm that shows each
  response's generation instruction. Also make the author audit rubric-free, and add an aspect-mean relabel arm to
  Experiment 2 as a baseline.
- **Fit:** a third explanation next to "mislabeled" and "too hard": procedure-dependent labels. The hardness filter
  discards exactly where the labeller's own two procedures disagree. It belongs in threats to validity now, and in
  the headline only if the rubric-free re-judge still reverses.

### 3.9 Pluralism: error, conflict or genuinely hard? (2026-10-30, exploratory)

UltraFeedback's four GPT-4 aspect ratings can be treated as four "users", as VPL does (`poddar2024personalizing`,
§7.1). Each non-tie pair then falls into one of four groups (Qwen2.5-7B ordering; computed by Claude, not yet
independently recomputed):

| Non-tie pairs | E20 | H20 | Panel reversed, H20 sample |
|---|---|---|---|
| All aspect ratings agree with the label | 81.5% | 35.8% | 3/63 (5%) |
| Aspect ratings split | 11.9% | 27.6% | 12/66 (18%) |
| All aspect ratings go against the label | 3.3% | 28.5% | 31/56 (55%) |
| All equal or missing | 3.3% | 8.1% | 3/14 |

- **Reading.** Hard pairs mix likely errors (aspects against the label), conflicting preferences (aspects split) and
  agreed pairs. This is the course's point that one pooled Bradley–Terry reward cannot represent conflicting
  preferences (ILO 6; Lecture 9).
- **Worked example** (prompt_id `145bb547…`, a FLAN task: "generate the corrected question"):
  - Hardness: 89th–92nd percentile under all four orderings.
  - UF-chosen (Falcon-40B, critique score 8.5) answers the question instead of correcting it.
  - UF-rejected (Llama-2-7B-chat, 7.0) restates it.
  - GPT-4's own aspect ratings favour the rejected response on helpfulness (1 vs 4), honesty (1 vs 5) and
    instruction following (2 vs 4). All six panel verdicts reverse the label.
  - The label came from one critique that called the chosen answer "accurate, well-structured, and adhered to the
    instructions".
- **Prior work (2026-10-30 search; `docs/related-work.md`).**
  - Yeh et al. 2024 (`yeh2024reliable`) already sorted reward-model-disputed human labels into mistakes (64%),
    subjective pairs and both-bad pairs, on HH.
  - Diverging Preferences (`zhang2025diverging`) shows LLM judges stay decisive on contested pairs. A unanimous
    panel reversal therefore needs a second, outside signal (aspect conflict, the rubric-free prompt) before it is
    called an error.
  - Not found anywhere: the three-way split applied to a difficulty selector's discarded set.
- **Correction.** Self-Curation's flip of its flagged UF pairs "does not show any significant performance
  improvement". Our notes had said it helped [verified 2026-10-30].

### 3.10 What the closest papers' reviewers said (2026-10-31)

Sources: the public OpenReview data saved in the git-ignored `runs/peer-reviews-2026-10-31/`. Quotes and ratings were
machine-checked against the saved data [verified].

| Paper | Where published | Public reviews |
|---|---|---|
| Yeh et al. v1, "How Reliable Is Human Feedback…" (`yeh2024reliable`) | ICLR 2025 submission, withdrawn by the authors after reviews | 4 reviews, rated 5, 5, 3, 3 out of 10 |
| Yeh et al. v2, position version (`yeh2025position`) | ICML 2025 Position Track, Accept (poster); PMLR 267 | Decision only; the flipping experiments were dropped from this version |
| PrefCleanBench (`yeh2025clean`) | NeurIPS 2025 Datasets & Benchmarks, Accept (poster) | 4 reviews, rated 4, 5, 4, 5 out of 6 |
| Secrets of RLHF II (`wang2024secrets`) | arXiv only [agent-reported] | none found |
| Self-Curation (`lee2025preference`) | NAACL 2025 | ACL reviews are not public |

**Objections we must answer:**
- **The label source.** ICLR reviewer of Yeh v1: "they are not selecting for when human feedback is unreliable (i.e.
  disagreement between humans) but for when human feedback disagrees with GPT-4."
  - UF's labels are GPT-4's, so a panel reversal could mean "disagrees with a GPT-4-like judge."
  - Answer with judges whose training is independent of GPT-4 and UF where possible, the rubric-free re-judge,
    agreement statistics, and the author audit.
- **Judge-only evaluation.** Same review: "Models trained on the cleaned version are only evaluated using GPT-4o."
  Our pre-plan design answered this with a judge-free co-primary (HelpSteer3 human pairs). The submitted plan
  evaluates on AlpacaEval 2.0, Arena-Hard-Auto and MT-Bench, all LLM-judged, so this objection is still open.
- **No definition.** PrefCleanBench reviewer: "the task lacks a concrete definition of what constitutes an
  inconsistent preference". So pre-register what "reversed", "contested" and "mislabelled" mean.
- **No human check.** PrefCleanBench reviewer: "The paper lacks human evaluation to establish ground truth for data
  cleaning". The author audit answers this. The submitted plan registers it: the three authors label 100 pairs, with
  Fleiss' κ as the agreement statistic.

## 4. Theory (the team proves both; cite the antecedents)

- **Prop. 1:** with flip rate ε in a margin bin and s = σ(u)(1−σ(u)), the information about the latent margin u is
  I = (1−2ε)²s² / [ε(1−ε) + (1−2ε)²s]. Uniform flips keep close calls the most informative. As ε → ½ near u = 0,
  their information is lost. This is the course's p(1−p) result, placed on the latent margin.
- **Prop. 2:** at initialization a pair's DPO gradient is −β(t−½)∇h. A set with label accuracy a therefore pushes
  in proportion to (2a−1), and flip-all maps a to 1−a. This is the classical identity 2η̄−1 = (1−2ρ)(2η−1); only the
  exactness at step 0 is DPO-specific. Consequence: when a ≈ ½, a flip-all null cannot measure the noise share,
  which is why Selective DPO's flip test was uninformative.

## 5. What is open

**Scientific questions (these are the result; Q1–Q3 as submitted on 2026-11-04):**
1. **Q1.** How many of the dropped pairs are mislabeled, how many are contested and how many are actually hard. The
   plan counts reversed, confirmed and contested pairs in the dropped half and compares them with the easiest pairs.
2. **Q2.** Whether fixing the mislabeled pairs (Audit DPO) beats dropping them (Selective DPO) or keeping them (DPO).
   The submitted plan states no decision rule for Q2.
3. **Q3.** How much of the ranking, and of the gain, comes from response length (Rand-50, Len-50, Easy-Len-50).
   Experiment 1's 82% length share among reversals makes length the sharpest threat. The plan states no decision
   rule for Q3; Keshav's earlier draft rule (an equivalence margin of 2 LC points) is the rule the team intends, but
   it is not in the submitted PDF.
4. Whether labels drive the penalty at all. The priors point both ways: the 10 hardest SQuAD items were all
   correctly labelled (Rodriguez et al. 2021), and Self-Curation's flip gave no significant gain on UF and hurt on HH.

Before the plan, the list also had "how much of the easy-over-hard gap label errors explain, net of random and length
placebos (F_rand, F_len)" and "panel flips vs length-matched flips". Both need the placebo flip arms, which the
submitted plan does not include; they stay open for the workshop version.

**Design as submitted (2026-11-04).**

| Item | Submitted plan |
|---|---|
| Data and selector | UltraFeedback, 1 epoch; Selective DPO's released difficulty scores (Qwen2.5-7B ordering), τ = 50 |
| Panel | Claude, Llama and Gemini judges, one per provider; rubric-free primary prompt; flip only when all three agree; disagreement = contested, label kept |
| Author audit | 100 pairs labelled by the three authors; Fleiss' κ |
| Policies | Qwen3 0.6B and 1.7B from SFT checkpoints, 3 seeds |
| Arms | DPO, Selective DPO, Audit DPO, Rand-50, Len-50, Easy-Len-50 (no placebo flip arms) |
| Evaluation | AlpacaEval 2.0, Arena-Hard-Auto, MT-Bench; raw and LC win rate, response length, MT-Bench turn scores |
| Compute | about 60 A100 GPU hours (about $200) plus about $80 for the judge API |

**A better filter (proposal, after the course-staff feedback).** Measure separately what the loss mixes: whether
independent judges agree with the label (reversed → flip, confirmed → keep) and whether the pair is hard without
reference to the label (ties and pairs the judges split on → treat as near-ties). The version closest to Selective
DPO's own concept borrows from Fantastic Bugs (`truong2025fantastic`): score each pair with models of increasing
size (e.g. Qwen3 0.6B → 8B). Agreement with the label that rises with size means beyond capacity; agreement that
falls with size means a wrong label (the "wrong answer key" signature); flat near ½ means ambiguous. This ladder
check costs about $1–3 in API calls [estimate] and needs a protocol. It is not in the submitted plan. Antecedents to cite,
not claim: Dataset Cartography, AUM, Alignment Data Map, Land & Bikel 2026.

The measurements the judge-panel calibration still owes are in `docs/plan.md` §3.4, and the decisions still
open are in `docs/plan.md` §12.

**Where the rest lives.** Experiment 2's design (frame, roles, panel rule, arms, evaluation, statistics) is in
`docs/plan.md` §3–§7, the timeline in §8, the budget in §9, and kill criteria and risks in §10. Judge pins, exclusions
and lifetimes are in `docs/protocol.md` and `docs/providers.md`.

## 6. Course connections (CS329H, Autumn 2026)

Lecture numbers, titles and dates are from the current lecture plan; the TA confirmed on Ed (2026-11-04) that number
and title are enough. Textbook §1.2 and §2.17 were re-checked on mlhp.stanford.edu on 2026-11-04; the other sections
are [agent-reported]. The full list is in `docs/course-connections.md`.

| Element | Textbook (Truong, Haupt & Koyejo) | Lecture | Use |
|---|---|---|---|
| DPO as Bradley–Terry MLE | §1.2; §3.7.5 | Lecture 5 (Parameter Learning from Preferences); Lecture 8 (Alignment in Practice) | Loss and signed difficulty |
| Fisher information p(1−p): "close competitions reveal more than blowouts" | §2.4.2.2; §2.21 | Lecture 7 (Efficient Preference Elicitation) | Prop. 1 |
| Random vs systematic noise | §2.9.1 | Lecture 6 (Bayesian Estimation for Preference Models) | Random vs length placebos; Prop. 2 |
| A selector picks pairs "it thinks are informative but are not" | §2.17 | Lecture 7 (Efficient Preference Elicitation) | Selective DPO's score depends on the label |
| RLAIF side effects: rubric literalism, judge bias | none | Lecture 8 (Alignment in Practice) | Rubric-free judge prompt; author audit |
| One BT model cannot represent conflicting preferences | none | Lecture 9 (Personalization) | Contested stratum; VPL |
| BALD: model-uncertain vs inherently noisy | §2.19 | Lecture 10 (Active Learning in Robotics) | Confirmed vs contested/tie vs reversed strata |
| No ties in Bradley–Terry | §1.4 | Lecture 2 (Choice and Counterfactuals) | Ties form their own stratum |

The submitted plan cites §1.2, §2.17, Lecture 8 and Lecture 9 (with VPL, `poddar2024personalizing`).

The course's Conclusion says "annotator disagreement is signal, not noise". UF has one labeller, so the panel's
disagreement with it is labeller error or ambiguity, not variation between annotators.

## 7. Key references

BibTeX is in `docs/references.bib`. `docs/related-work.md` has one line per reference and the full list.

| Role here | Bib keys |
|---|---|
| The selector, the claim tested, the released orderings (Selective DPO, ICML 2025) | `gao2025principled` |
| The easy-vs-hard reconciliation: Wibisono et al. (NeurIPS 2026; the DATA-FM workshop version was read) and Huang et al. (ICML 2025) | `wibisono2026easier`, `huang2025larger` |
| Flip-all on UF with DPO (Self-Curation, NAACL 2025) | `lee2025preference` |
| Targeted vs random relabelling under DPO (Probe-Based Attribution; RLTHF, ICML 2025) | `xiao2026probebased`, `xu2025rlthf` |
| Judge flag → flip → random placebo (EMNLP 2025) | `nahum2025llms` |
| Self-flip routing on UF; 22.9% RM–UF disagreement prior (PLC-DPO) | `cho2026plcdpo` |
| 12.1% score ties in UF-binarized (Guo et al., *TODO: Enhancing LLM Alignment with Ternary Preferences*, ICLR 2025) | `guo2025todo` |
| Error correlation among LLM judges | `hossain2026agreement` |
| Measurement-theory flags for invalid benchmark items (Fantastic Bugs); the basis for a label-free test of hard vs mislabeled | `truong2025fantastic` |
| Rewrite beats delete (SFT) | `epifano2026correct` |
| Remove vs flip in whole-dataset cleaning (PrefCleanBench) | `yeh2025clean` |
| The hardest items can be correctly labelled | `rodriguez2021evaluation` |
| Self-confidence flags; removal vs random removal (Confident Learning) | `northcutt2021confident` |
| Noise-rate identities behind Prop. 2 | `natarajan2013learning`, `vanrooyen2015learning`, `raykar2012eliminating`, `menon2015learning`, `beigmanklebanov2009annotator` |
| Cite only: losses under injected noise (ROPO, rDPO, cDPO, Dr.DPO, SymPO) | `liang2025ropo`, `chowdhury2024provably`, `mitchell2023note`, `wu2025robust`, `nishimori2025symmetric` |
| Cite only: length-structured flips (GAPO, CNRPO, FA-DPO) | `cho2026learning`, `afzali2025one`, `xu2026human` |
| Cite only: RE-PO, which calls difficulty "orthogonal to label correctness", the assumption we test | `cao2026repo` |
| Datasets: UltraFeedback / UF-binarized, RewardBench 2, HelpSteer3, UltraChat-200k, AlpacaEval (pins in `dpoaudit/constants.yaml`) | `cui2024ultrafeedback`, `malik2026rewardbench`, `wang2025helpsteer3`, `ding2023enhancing`, `dubois2024lengthcontrolled` |
