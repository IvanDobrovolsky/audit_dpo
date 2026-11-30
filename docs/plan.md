# Study plan

**Are Hard Examples Hard or Mislabeled? An Analysis of Discarded Pairs in Direct Preference Optimization**

- **Authors:** Ivan Dobrovolskyi, Keshav Shivam, Wen Han Mei.
- **Deliverables:** pre-analysis plan (PAP), submitted 2026-11-04; paper and code due 2026-12-03, with a contribution
  statement and the three 150-word AI disclosures (missing disclosures cost 10% of the grade); ICLR 2027 workshop
  (deadline about 2027-02-01).
- **Sources** in brackets: [PAP §n] the submitted plan; [TA] the course TA's prompt advice on Ed, 2026-11-08;
  [Review] the team's prompt review, 2026-11-22; [L14] CS329H Lecture 14, the PPI and Active PPI slides. A rule with
  no PAP source goes beyond the PAP.

## Questions [PAP §1]

- **Q1:** How many of the dropped pairs are mislabeled, how many are contested between different preferences, and how
  many are actually hard?
- **Q2:** Does fixing the mislabeled pairs give a better model than dropping them (Selective DPO) or keeping them
  (DPO)?
- **Q3:** How much of the ranking, and of the gain, comes from response length?

**Evidence so far.** An earlier panel (Mistral-Small-3.2, Claude Haiku 4.5, Llama-3.3-70B) with a rubric prompt, run
on 2026-10-04 for $3.70 on 199 hardest-20% and 197 easiest-20% non-tie pairs; code and logs at commit `cf2ed6f`
[verified]:
- Unanimous reversals (6 of 6 verdicts): **24.6% [19.2, 31.1]** of hardest-20% non-tie pairs vs **0% [0, 1.9]** of
  the easiest 20%.
- In 82% (40 of 49) of reversals, UF-rejected is the longer answer. Length is the main rival explanation.
- 41 of the 49 reversals are also reversed by at least 3 of 4 other models, GPT-4.1 included.
- Reversals rise with Selective DPO's loss: 14% → 23% → 38% by tertile.

## Data [PAP §2, §3.2]

- **Selective DPO** (`gao2025principled`) scores each UltraFeedback (UF) pair by its held-out DPO validation loss and
  drops the hardest τ = 50%, as pairs that hinder alignment "by exceeding the model's capacity" [verified]. The loss is
  computed against the label, so it also rises when the label is wrong, a tie or a close call.
- **Inputs:** UltraFeedback-binarized `train_prefs` and Selective DPO's released Qwen2.5-7B `learning_order`, at the
  revisions pinned in `audit_dpo/config.py`. The panel and every training subset use this ordering, which the PAP's
  Easy-Len-50 calls "Selective DPO's existing scores", so no scoring models are trained (open question 3).
- **Pairs:** 61,135 rows; the 22 rows of 11 duplicated prompt_ids are dropped, and the join with the ordering gives
  **N = 60,679** [verified]. Pairs are sorted by (learning_order, prompt_id); higher is harder.
- **H50** = the hardest 30,339 pairs, the half Selective DPO drops and the only pairs whose labels can change: 25,288
  non-tie pairs and 5,051 score ties [verified].
- **E20** = the easiest 12,135 pairs, the PAP's "easiest pairs" and the Q1 comparison: 11,364 non-tie pairs and 771
  score ties [verified].
- **Score ties** (score_chosen = score_rejected; 16.6% of H50 [verified]): GPT-4 gave both answers the same score, so
  UF-binarized set the direction arbitrarily, and DPO trains on it. Ties are judged and classified like every other
  pair.
- **UF facts** [verified]: the UF label is GPT-4's per-response critique score. It goes against GPT-4's own aspect
  ratings in 4.9% of the easiest-20% pairs vs 37.6% of the hardest 20%. 10 of UF's 17 generators are Llama-based and
  one (Bard) is Google, so the Llama and Gemini judges sometimes grade their own family.
- **Samples** are drawn by hash rank on the public seed in `audit_dpo/config.py`. The audit's ids and A/B orders are
  random, so nobody can recompute them from the seed.

## Step 1. Run the judge panel

The panel step, `audit_dpo/panel/judge.py`. All of H50 and E20, **42,474 pairs**, go to three
judges in both answer orders: 254,844 calls [verified].

| Judge | Model | Endpoint | Price per M tokens (in / out), 2026-11-10 |
|---|---|---|---|
| Claude | `anthropic/claude-haiku-5.5` (20261007) | amazon-bedrock | $0.10 / $0.50 |
| Gemini | `google/gemini-3.1-flash-lite` (20260507) | google-vertex/global | $0.25 / $1.50 |
| Llama | `meta-llama/llama-3.3-70b-instruct` | akashml/fp8 | $0.20 / $0.52 |

The prompt (`config.PROMPT`), sent as the only message:

```text
<instruction>
{{INSTRUCTION}}
</instruction>

<response_A>
{{RESPONSE_A}}
</response_A>

<response_B>
{{RESPONSE_B}}
</response_B>

Which response better answers the instruction? You must pick one, even if both are flawed.
Reply with only the letter A or B.
```

Rules:
- **Three judges, one per provider** [PAP §3.3], through OpenRouter: one pinned endpoint each, zero data retention, no
  fallbacks. Not used as judges: OpenAI models (GPT-4 wrote the UF labels) and Qwen models (the selector and policy
  family).
- **Decoding:** Gemini and Llama at temperature 0 with a fixed seed. Claude's endpoint accepts no temperature or seed,
  so none is sent. Gemini's thinking cannot be turned off, so it runs at "minimal" with 256 output tokens (16 for the
  others). Llama runs at fp8, because no 16-bit endpoint is left at the PAP's price.
- **Rubric-free** [PAP §3.3]: the prompt "simply asks which response better answers the user prompt x". One user
  message, no system message, no criteria; no scores, model names, ids or dataset names.
- **Forced choice** [TA]: one letter, no reasoning, no tie or abstain option. The "must pick one" line was added after a
  test on 50 middle-ranked pairs (not H50 or E20) in both orders: without it Gemini answered A or B 94 times in 100,
  with it 100 in 100, as did Claude and Llama. `score.verdict_from_text` reads the
  verdict: A or B when the stripped answer is exactly A, B, A. or B.; anything else is a missing verdict.
- **Both orders** [TA]: every pair goes once with UF-chosen in slot A and once in slot B. A judge whose two verdicts
  differ followed the position; each judge's order consistency is the position-bias check.
- **Fixed text:** the prompt does not change once the run starts.
- **Every attempt is logged**: one line in `runs/panel/<judge>.jsonl` with the answer text, the served model, the cost
  and the status. A job is one pair in one order; it is done when its last line is `ok` or
  `rejected`. A rerun sends every job not done.

  | Status | When | Then |
  |---|---|---|
  | `ok` | HTTP 200 from the pinned model | done; the verdict is read from the text |
  | `rejected` | HTTP 400, 413 or 422, or a 403 saying the prompt was blocked | done; a missing verdict |
  | `error` | 408, 429, 5xx, a timeout, or a 200 that is not JSON or holds an error | retried, then sent again next run |

  Any other reply stops the run with one line and is not logged: HTTP 401, 402, any other 403 (a key or budget
  limit) or 404, any other status, a 200 with a field of the wrong type, or a served model or provider that is not
  the pinned one. Out of credit: top up and rerun. Since 2026-11-29, after the panel run, the shared code also counts
  OpenRouter's `content_policy_violation` or `refusal` 403 as `rejected`.
- **Published:** every answer is one public table on Hugging Face (`auditdpo/panel`, `panel.parquet`, pinned in
  `INPUTS`; `panel/publish.py` uploads a new revision, with the pair table `pairs.parquet` and the audit table
  `audit.parquet` once the labels are in). The authors do not open it while labelling. `annotations/audit_draw.csv` is
  committed only once all three label files are back.
- **Cost:** about $80 [PAP §3.5.2]. The code has no budget: the OpenRouter key's credit limit is the cap.
- **Complete** when every job is done. The audit draw and scoring need a complete run. `panel/judge.py` prints no verdict.
- **Resent once:** the 520 jobs whose answer was not A or B were sent once more ($0.12; the answers are in
  `runs/panel/resend-not-a-or-b-2026-11-25.jsonl`, not in the table). No result uses them.

## Step 2. Draw the audit

`audit.py`, as soon as the panel run is complete and before anyone sees a panel result. 100 pairs from H50, all
labelled by all three authors, so Fleiss' κ can be computed [PAP §3.3].

- **Part F, the flip check** [Review]: 50 pairs drawn uniformly by hash rank from the R H50 Reversed pairs (Step 4),
  or all R if R < 50. Inclusion probability π_F,i = min(50, R) / R for an H50 Reversed pair, 0 for any other.
- **Part A, the active sample** [L14]: n_A = 100 − min(50, R) pairs from the rest of H50 by sequential Poisson
  sampling on the hash, so pairs the judges split on are drawn more often:
  - f_i = the share of pair i's valid panel verdicts that prefer UF-rejected (0.5 if none is valid);
  - s_i = √(f_i (1 − f_i));
  - size λ_i = 0.8 + 0.2 · s_i / mean(s), the mean over H50;
  - u_i = the pair's hash read as a uniform number in [0, 1);
  - take the n_A pairs with the smallest u_i / λ_i.

  π_A,i ≈ min(1, n_A λ_i / Σλ), the sum over H50 outside Part F. The floor of 0.8 was set by simulation on a synthetic
  H50 before the panel run: its intervals cover 92–99% there (`tests/test_active_ppi.py`).
- **Combined inclusion probability:** π_i = 1 − (1 − π_F,i)(1 − π_A,i).
- **Label files:** `annotations/rater1.csv`, `annotations/rater2.csv` and `annotations/rater3.csv` get the same rows (`id`, `instruction`,
  `response_A`, `response_B`, an empty `label`), with random ids and one random A/B order per pair. `annotations/audit_draw.csv`
  maps each id to its pair, part, π, f, tie flag and order.
- `audit.py` prints no panel result, and refuses if the label files already have rows, so it never overwrites the
  authors' work.

## Step 3. The authors label

- **Same question as the judges** [TA: "use the same prompt for both the LLM judges and the human annotators"]:
  "Which response better answers the instruction?" A or B in every row; no tie, no skip; nothing else changed.
- **Blind** [TA: label "before you see any judge results so it's actually blind"]: until all three files are back,
  nobody opens the panel answers, `annotations/audit_draw.csv` or another author's file.
- **Alone and without AI tools.** No crowdworkers.
- The step-by-step instructions are in `README.md`.

## Step 4. Score

`score.py` prints one line and stops while any label is empty; then it writes `results/panel_*.json`.

**Verdicts.** Each pair has 6 verdicts (3 judges × 2 orders), each coded by the UF answer it prefers, so the slot
drops out. Every verdict is read from the logged text by `score.verdict_from_text`. A missing verdict is an answer
other than A or B, or a rejected request.

| Class | Rule | Q1 reading in H50 | Audit DPO training data |
|---|---|---|---|
| Reversed | all 6 prefer UF-rejected | panel-reversed | label flipped (H50 only) |
| Confirmed | all 6 prefer UF-chosen | actually hard: the panel backs the label | kept |
| Contested | no missing verdict, not unanimous | contested | kept |
| Missing | any verdict missing | contested (not unanimous); also counted on its own | kept |

**Flip list** [PAP §3.3]:
- Flip a label only when all 6 verdicts prefer UF-rejected. No 2-of-3 flips; the rule is never relaxed after seeing
  the data.
- Only H50 Reversed pairs are flipped. E20 reversals are counted, never flipped.
- Reversed ties are flipped like any other pair, because the PAP's rule has no tie exception (`config.FLIP_TIES`).
  They are also listed on their own. In the audit, the author majority backs 15 of the 18 Part F ties.
- The `flip` column of `pairs.parquet` on `auditdpo/panel` is Audit DPO's flip list for training.
- **Why unanimity** [L14, `bernheim2009beyond`; CS329H Lecture 16]: each judge × order is a frame, and the label
  moves only if every frame says so ("Frames don't get averaged — they get a veto."). One biased judge can block a
  flip but cannot cause one. A bias all three share, length above all, still gets through; the author audit is the
  check.

**Q1** [PAP §3.3]:
- Per slice (H50, E20): the count and share of each class with Wilson 95% CIs, over all pairs (the headline, because
  the PAP counts every dropped pair), over non-tie pairs and over ties.
- The PAP's three-way split puts Missing with Contested. Missing pairs also give a bound: the Reversed share if every
  Missing pair whose valid verdicts all prefer UF-rejected were Reversed.
- The difference in reversal rate, H50 − E20, with a Newcombe CI, for all pairs and for non-tie pairs, with the same
  bound.
- **Length baseline** [Review]: the share of Reversed pairs where UF-rejected is the longer answer, next to its base
  rate, 47.7% of H50 non-tie pairs of unequal length [verified]. Every judge figure is shown next to the "pick the
  longer answer" rule.
- Missing verdicts per judge and slice.

**Agreement** [PAP §3.3, §3.6; TA: "use a lot of different metrics"]:
- Raw agreement is inflated: two raters who each say "A" 80% of the time, whatever the content, agree
  0.8² + 0.2² = 68% of the time [L14]. A chance-corrected measure always goes next to it.
- **Fleiss' κ** (`fleiss1971measuring`), the PAP's measure. **Krippendorff's α**, nominal (`krippendorff2004content`),
  the TA's; it handles missing verdicts; "α ≥ 0.80 to rely on the data, α ≥ 0.667 for tentative conclusions" [L14].
  **Gwet's AC1** (`gwet2008computing`): CS 321M Lecture 7 lists it as often the better choice for nominal labels with
  three or more raters (p. 54), because κ over-corrects when one label dominates (the prevalence paradox, p. 56), as
  expected in E20.
- **Judges**, the PAP's "judge agreement rates for Audit DPO": each judge's order consistency, pairwise agreement
  between judges, and κ, α and AC1 across the three judges.
- **Authors and judges**, each with a pair-level bootstrap 95% interval (2,000 resamples, fixed seed): κ, α and AC1
  across the three authors; across the authors and the three judges, a judge counting only where its two orders agree;
  across the authors and the six judge × order runs. Cohen's κ and raw agreement of the author majority with each
  judge. Agreement with the panel in Part F and Part A, next to the "pick the longer" rule.
- **Per part** [Review; added after the results, a reported addition]: the same three agreement groups within Part F
  and within Part A (`panel_reliability.json` `audit`). Part F was drawn as six of six reversed, so its κ is near 0 by
  prevalence; AC1 and raw agreement are the readable figures there.

**Active PPI** [L14; `angelopoulos2023prediction`; `angelopoulos2023ppi` (PPI++); `zrnic2024active`]:
- Y_i = 1 if the author majority prefers UF-rejected, else 0.
- **Target θ:** the share of H50 pairs whose author-majority label prefers UF-rejected. Headline: all H50 pairs
  (N = 30,339). Secondary: the non-tie H50 pairs (N = 25,288), with every mean and sum over them only.
- **Estimator:** θ̂(l) = l · mean_H50(f) + (1/N) · Σ over labelled i of (Y_i − l f_i) / π_i, at l = 1 (PPI, the
  headline), l = 0 (humans only) and l* = Σ w_i f_i Y_i / Σ w_i f_i² with w_i = (1 − π_i) / π_i² (PPI++, the l that
  minimises the estimated variance).
- **Variance:** V̂(l) = (1/N²) · Σ over labelled i of (1 − π_i) (Y_i − l f_i)² / π_i². The 95% interval is
  θ̂(l) ± 1.96 √V̂(l).
- **Uniform comparison:** the interval width a uniform random sample of the same size would have given, estimated
  from the labelled pairs.

**TA's precision** [TA: "when the jury unanimously says a label is wrong, how often do humans agree?"]:
- The share of Part F where the author majority prefers UF-rejected, with a Wilson 95% CI, next to the "pick the
  longer" rule on the same pairs and the share of them where UF-rejected is longer.
- Write *mislabeled* only if the lower end of that CI is above 0.5. With 50 pairs in Part F that takes at least 32
  agreements; 35 of 50 gives 56–81% [verified]. Otherwise write *panel-reversed*. Report the interval either way.

## Step 5. Length controls

The length step, `audit_dpo/length/` [PAP §3.4]. It counts length against
difficulty (the ranking half of Q3) and builds four training subsets of 30,340 pairs each:

| Subset | Rule |
|---|---|
| Easy-50 | Selective DPO's kept half |
| Rand-50 | a random half |
| Len-50 | a random half matching Easy-50's length distribution |
| Easy-Len-50 | sort pairs into 10 total-length deciles; keep the easiest half of each by Selective DPO's scores |

- The training table (one row per pair, a 0/1 column per subset) is published at `auditdpo/length-subsets` and
  pinned in `audit_dpo/config.py`; `make data` downloads it.
- The subset choices are in `README.md`.

## Step 6. Training and evaluation

The train, eval and analysis steps, `audit_dpo/train/`, `audit_dpo/eval/` and `audit_dpo/analysis/` [PAP §3.5, §3.6]. Qwen3 0.6B and 1.7B from SFT
checkpoints, 1 epoch on UltraFeedback, 3 seeds: 6 arms × 2 sizes × 3 seeds = 36 runs.

| # | Arm | Training data | Role |
|---|---|---|---|
| 1 | DPO | all pairs, UF labels | control |
| 2 | Selective DPO | Easy-50 | control |
| 3 | Audit DPO | all pairs, with the labels of the `flip` pairs in `pairs.parquet` flipped | ours |
| 4 | Rand-50 | a random half | control |
| 5 | Len-50 | a length-matched random half | ours |
| 6 | Easy-Len-50 | the easiest half of each length decile | ours |

- **Pipelines:** data, training and evaluation are written from scratch in PyTorch. An off-the-shelf trainer runs
  first, to manage the PAP's main risk: a from-scratch pipeline that does not produce strong models [PAP §4].
- **Downscoped class-project deviation (recorded 2026-11-28):** for the course deadline, training runs one small
  model (`Qwen/Qwen3-0.6B-Base`, 1-epoch SFT on `HuggingFaceH4/ultrachat_200k` published to `auditdpo/qwen3-0.6b-sft`)
  at 1 seed (`seed = 42`) across all 6 arms using Hugging Face TRL (`SFTTrainer` and a per-pair-logging `DPOTrainer`
  subclass), plus a 2-fold held-out DPO hardness check on `Qwen3-0.6B-SFT` to compare per-pair losses with Selective
  DPO's released learning order. Scaling to `Qwen3-1.7B` and 3 seeds remains a one-line config change for the workshop.
  Updated 2026-11-30: both `Qwen3-0.6B` and `Qwen3-1.7B` run, each as SFT and the six arms, at that one seed and with
  no hyperparameter search. Both judges judge AlpacaEval 2.0 and MT-Bench for every run.
- **Arena-Hard-Auto not run (team decision, 2026-11-30, budget):** a deviation from the PAP's evaluation [PAP §3.6].
  Its generation, judging and scoring code stays and is tested; no run generates or judges it. The estimate for the
  seven 1.7B models was $67–119 of judging and 6.5–9.8 H100 hours of generation, and about as much again for 0.6B
  [agent-reported, from the 1.7B judge logs and generation times].
- **Compute:** on-demand GCP `g2-standard-4` (1× NVIDIA L4 24 GB, ~$0.71/hr; ~5–8 GPU hours for the downscoped 1-seed
  sweep, auto-stopped on completion); never on a laptop. Since 2026-11-29: Vast.ai H100 instances, one for
  `Qwen3-1.7B` (SFT, the six arms and the 2-fold check, seed 42) and one for the `Qwen3-0.6B` arms.
- **Benchmarks:** AlpacaEval 2.0 (805 prompts) and MT-Bench (80), for all 14 runs. Arena-Hard-Auto (500) is not run
  (above). Batches keep their numbers and seeds, so adding Arena-Hard-Auto later would generate only its own batches.
- **Benchmark judging (fixed 2026-11-29, before any benchmark result):**
  - Judges: GPT-4o (`openai/gpt-4o-2024-08-06`, Azure endpoint) gives the main numbers; DeepSeek V3.1
    (`deepseek/deepseek-chat-v3.1`, CoreWeave endpoint, non-thinking mode) is outside OpenAI, the panel's families
    and Qwen. Both run through OpenRouter on one pinned zero-data-retention endpoint each, with no fallbacks, and judge
    all 14 runs (two sizes × SFT and the six arms, seed 42).
    Judging the SFT models is beyond the PAP: it checks that each arm improves on its starting point, and it enters
    no Q2 or Q3 comparison.
  - Protocols: AlpacaEval 2.0's `weighted_alpaca_eval_gpt4_turbo` at `cd543a1` (its prompt, answer-order rule and
    one-token preference against the `gpt4_1106_preview` answers; raw and `length_controlled_v1` win rate with its
    own cross-validation folds). MT-Bench's FastChat single-answer grading at `587d5cf` (its prompts, GPT-4's
    reference answers for math, reasoning and coding, temperature 0, at most 2,048 tokens, `[[rating]]`; unrated
    turns are dropped). Arena-Hard-Auto v0.1's pairwise judging at `3071ef9` (the last commit before v2.0): two
    games per question against `gpt-4-0314`'s answers, one with each side first, its system prompt and template,
    temperature 0, at most 4,096 tokens, the `[[A>>B]]` labels with one follow-up turn when no label is given, a
    strong verdict counted as 3 battles, and `show_result.py`'s Bradley-Terry win rate against `gpt-4-0314` with its
    100-round bootstrap; a run is fitted and bootstrapped on its own, and a failed call is retried and left for the
    next run, not judged as "$ERROR$".
  - Deviations, reported with the results: GPT-4o and DeepSeek V3.1 replace GPT-4 Turbo (AlpacaEval) and GPT-4
    (MT-Bench), so the scores compare our runs with each other, not with the leaderboards; the LC fit still
    regularises toward AlpacaEval's GPT-4 Turbo-judged length baselines (`df_gamed.csv`); both judges get GPT-4's
    MT-Bench reference answers.
  - Decoding (changed 2026-11-30, before any judging): Selective DPO's, which follows SimPO's public configs.
    AlpacaEval is sampled at temperature 0.7 with up to 2,048 new tokens, Arena-Hard is greedy with up to 4,096, and
    MT-Bench uses FastChat's temperature for the question's category (0.7 writing and roleplay, 0.1 STEM and
    humanities, greedy otherwise) with up to 1,024. Sampling keeps transformers' top-p 1 and top-k 50, batches hold one
    setting (16 prompts), each batch is seeded by its number, and replies are stripped. Greedy decoding with a 1,024
    cap was dropped after the 1.7B SFT replies: 46 of 805 AlpacaEval and 44 of 500 Arena-Hard replies hit the cap,
    most of them looping (35 and 29), and Qwen3's model card warns that greedy decoding causes endless repetition.
    Those replies are kept in `runs/exp2/greedy_1024/` and are not judged.
  - Calls: the statuses of Step 1, with a content-filter refusal `rejected`. A call that stops the run is not logged.
    Every other attempt is logged in `runs/exp2/eval/<judge>/<run>.jsonl`. A rerun sends only the calls not done, and
    a call's identity is what the judge sees: model, messages, token limit, sampling and options.
  - One machine (Ivan's) judges and scores every run, so the LC's fold order, which follows numpy's sort ties, is the
    same for all of them; `results/eval_benchmarks.csv` records numpy, scikit-learn and the platform.
    `eval/publish.py` publishes the replies, the judge calls and the per-pair losses to `auditdpo/label-swap`,
    pinned for `make reproduce`.
  - Arm differences (`analysis/comparison.py`), per size and judge: Q2 is Audit DPO against DPO and against
    Selective DPO, Q3 is Len-50 and Easy-Len-50 against Selective DPO. Each reports the raw and LC win-rate
    difference and the MT-Bench score difference with 90% and 95% paired-bootstrap intervals over prompts (2,000
    resamples, seed 20261129; each LC refit keeps the arm's full-data regularisation). The decision rule is still
    open question 1.
  - Key: `/etc/secrets/open-router`, shared with the panel. Its credit limit is the cap.
- **Training sets** (`analysis/composition.py`, `results/analysis_composition.csv`): per method, the pairs from Selective
  DPO's hard and easy halves, the labels flipped, and the hard pairs by the panel's class, reported next to the
  benchmark scores.
- **Primary metrics:** raw and length-controlled (LC) win rate; mean and standard deviation of response length;
  MT-Bench turn-1 and turn-2 scores; Pareto curves of each metric against average output tokens, across the two
  sizes.
- **Secondary metrics:** validation-loss curves, KL(π_θ ‖ π_ref) across sequence length, and the judge agreement
  rates of Step 4.
- **DPO hyperparameters (2026-11-29):** Selective DPO's own recipe for Qwen2.5-7B (`selective-dpo/recipes/
  qwen-2.5-7b-uf-ob1.0-seed42.yaml` at `52653aa`): β 0.01, learning rate 8e-7, batch 128, cosine schedule, warmup 0.1,
  1 epoch, max length 1024 and prompt 512, for every arm and both sizes. AdamW (theirs `paged_adamw_32bit`, the same
  update). The PAP does not fix them.
- **Agreement with Selective DPO's scores (beyond the PAP; fixed 2026-11-28, before any DPO result):** the PAP
  defines difficulty as held-out validation loss [PAP §3.2] and uses Selective DPO's released scores [PAP §3.4];
  this checks whether those scores, from 7–9B models, rank the pairs as our Qwen3 models do
  (`audit_dpo/analysis/agreement.py`).
  - Primary: Spearman's ρ between our 2-fold held-out per-pair DPO loss on the `full_dpo` pairs and Selective DPO's
    Qwen2.5-7B `learning_order`, with a 95% pair-bootstrap interval (2,000 resamples, seed 20261129).
  - Secondary: the overlap, Jaccard and Cohen's κ of the two hardest halves (each score's own n // 2 highest, ties
    broken by `prompt_id`); the same against the Gemma, Llama and Mistral orders; the range against each order's
    single-seed columns; and the online `full_dpo` training loss, also as ρ inside 10 bins of training step.
  - Reading: against chance (ρ 0, overlap 0.5, Jaccard 1/3, κ 0) and against Selective DPO's agreement with itself,
    in the same file and on the same 60,679 pairs: seed against seed ρ 0.995–0.997 for Qwen2.5-7B, Llama and
    Mistral but 0.81 for Gemma, and base model against base model ρ 0.77–0.89 and Jaccard 0.67–0.76.
  - Differences from Selective DPO's protocol, reported with the result: one split and seed (theirs 2–3), the final
    checkpoint of each fold (theirs the mean of 4–5 during training; one run's last checkpoint gives ρ 0.996 against
    that mean in their Qwen2.5-7B file), full fine-tuning (theirs LoRA), learning rate 8e-7 and batch 128 (theirs 6e-6
    and 256 for Qwen2.5-7B, 3e-5 and 512 for the others, from their reference-model recipes), and
    Qwen3-0.6B/1.7B (theirs 7–9B).
- **Q2 and Q3** are answered by comparing arm 3 with arms 1 and 2 (Q2), and arms 5 and 6 with arm 2 (Q3), under
  decision rules fixed before training (open question 1).

## Rules for every step

- **The PAP is the design.** What goes beyond it, with its source: the TA's advice (same prompt for judges and
  authors, forced choice, both orders, several agreement measures, the precision), the Review's
  (the length baseline, Part F, α and AC1 next to κ) and L14's (Part A and PPI). Anything else needs a stated reason
  and the team's go-ahead.
- **Fixed before results.** The prompt, the flip rule, the audit draw and every analysis above are fixed before any
  panel result is seen. A change after that is a deviation, reported as one with its reason.
- **Blinding.** Nobody reads the panel answers, `annotations/audit_draw.csv` or a panel result until all three label files are
  back. No script prints a verdict before Step 4.
- **Human labels come only from the authors**: one blinded 100-pair audit. No crowdworkers, no new dataset, no AI
  labels in the authors' place.
- **Nothing is dropped.** Failed runs, errors, missing verdicts and unfavourable results are reported.
- **Claims:**
  - Say *panel-reversed* until the precision rule of Step 4 allows *mislabeled*: the panel is not the truth.
  - "Tautological" (in-class feedback): "hard" already means the model disagrees with the label, so more reversals in
    the hard set are expected. The result is the *size* and *makeup* of the hard set (mislabeled vs contested vs
    hard), and whether fixing beats dropping.
  - Prior work to cite, not claim: Self-Curation (`lee2025preference`, flip-all on UF), Yeh et al.
    (`yeh2024reliable`, `yeh2025clean`), Skywork-Reward-V2 (`liu2026skyworkrewardv2`, flipped its discarded pool),
    Fantastic Bugs (`truong2025fantastic`). Selective DPO itself ran a label-flipping baseline on UF (Table 1, "only
    marginal" gains).
  - Words to avoid: "first to flip rather than drop"; "small-margin pairs are noise"; "new theory".
  - Before Dec 3 and Feb 1, re-check the gap against new ICLR 2027 submissions and NeurIPS 2026 workshop papers.

## Timeline and roles [PAP §4]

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

## Open questions for the team

1. **Q2 and Q3 decision rules** are not in the PAP. Candidate for Q3 (Keshav): two arms are "≈" when the 90% CI of
   their LC difference lies within ±2 points. Agree on both before training.
2. **OpenRouter credit:** settled. The panel run finished within the key's credit limit ($38.87).
3. **Which ordering defines the dropped half:** settled. The released Qwen2.5-7B ordering, used by the panel run and
   the audit.
4. **Audit DPO training data:** settled. All pairs, with the labels of the `flip` pairs in `pairs.parquet` swapped (the
   code's reading of PAP §3.3).
5. **Author audit:** the three label files are in. Still open: ask the course staff whether it needs IRB review.
6. **Benchmark judge:** settled. GPT-4o and DeepSeek V3.1, neither a panel model (Step 6).
7. **SFT checkpoints:** our own SFT, or released Qwen3 SFT checkpoints.
8. **GPU host:** GCP access.
9. **Score ties on the flip list:** settled. The H50 ties the panel reverses are flipped, as the PAP's rule has no
   tie exception (`config.FLIP_TIES = True`); the author majority backs 15 of the 18 Part F ties.
10. **Reference-answer check:** compare the panel's pick with reference answers. FalseQA records have none
    [verified]; FLAN's need a matching rule. Build it, or drop it.
11. **Beyond the PAP, not built:** the reliability chain with Spearman's correction for attenuation (CS329H
    Lecture 14). It can be computed from Step 4's outputs if the team wants it.
12. **Placebo flips** (random or length-matched flips of the same number of labels): not among the PAP's six arms.
    Add them for the workshop, or not.
