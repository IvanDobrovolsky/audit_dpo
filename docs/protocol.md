# Judge-panel protocol

Audit DPO (PAP §3.3) labels pairs with a panel of three LLM judges. The panel's settings (judges and their pins,
the prompt, the pairs it judges, the budget, audit settings) live in `experiment_01_judge_panel/config.py`. The
dataset pins, the seed and the pair counts live in `audit_dpo/config.py`. The code is the scripts next to
`config.py`, run in the order of §9.

## 1. Commitments

| Source | Commitment | Section |
|---|---|---|
| PAP §3.3 | Three judges, one per provider: Claude, Llama and Gemini | §3 |
| PAP §3.3 | A rubric-free pairwise prompt that "simply asks which response better answers the user prompt x" | §4 |
| PAP §3.3 | Flip y_w and y_l only when all three judges agree. Pairs the judges disagree on are contested and keep their label | §5 |
| PAP §2 | Audit the labels, "but only for the pairs Selective DPO drops" | §2, §5 |
| PAP §3.3 | Q1: count the dropped pairs the panel reverses, confirms or marks as contested, and compare with the easiest pairs | §5 |
| PAP §3.3 | The authors annotate 100 pairs and measure Fleiss' κ | §8 |
| PAP §3.6 | Judge agreement rates for Audit DPO (a secondary metric) | §6 |
| PAP §3.5.2 | About $80 of API cost; the panel run stops at a budget of $80 | §9 |
| TA | "use the same prompt for both the LLM judges and the human annotators"; label "before you see any judge results so it's actually blind" | §4, §8 |
| TA | "Prompt perturbations matter a lot for LLMs": two rewordings on the audit pairs, report only | §7 |
| TA | "Force the LLMs to choose a winning or losing option rather than abstaining, and test position bias" by swapping the order | §4 |
| TA | "use a lot of different metrics", Krippendorff's α among them, and precision: "when the jury unanimously says a label is wrong, how often do humans agree?" | §6, §8 |
| Review | The "pick the longer" baseline next to every accuracy figure, invalid counts, and "panel-reversed" rather than "mislabeled" | §5, §8 |
| Review | 50 reversed pairs in the author audit (Part F), κ plus α and AC1 | §8 |
| Lecture 14 | An active sample (Part A) and prediction-powered inference for the share of H50 the authors reverse | §8 |

TA: the course TA's advice on Ed (2026-11-08). Review: the team's prompt review
(`runs/prompt-review-2026-11-22/report.md`). Lecture 14: CS329H Lecture 14, the PPI and Active PPI slides.

## 2. Data

- UltraFeedback-binarized (UF) `train_prefs` and Selective DPO's released Qwen2.5-7B `learning_order`, at the pinned
  revisions.
- 61,135 rows. The 22 rows of 11 duplicated prompt_ids are dropped, and the join with the ordering gives
  **N = 60,679** [verified]. Pairs are sorted by (learning_order, prompt_id); higher = harder.
- **H50** = the hardest 30,339 pairs, the half Selective DPO drops: 25,288 non-tie pairs and 5,051 score ties
  [verified].
- **E20** = the easiest 12,135 pairs, the PAP's "easiest pairs" and the Q1 comparison: 11,364 non-tie pairs and 771
  score ties [verified].
- **Panel run** = H50 + E20 = **42,474 pairs** [verified].
- **Score ties** (score_chosen = score_rejected; 16.6% of H50 [verified]): GPT-4 gave both answers the same overall
  score, so UF-binarized set the chosen/rejected direction arbitrarily, and DPO trains on that direction. Ties are
  judged and classified like every other pair. `config.FLIP_TIES` decides whether a panel-reversed H50 tie is
  flipped. It is `True`, because the PAP's flip rule has no tie exception. Keeping tie labels would be a deviation
  from the PAP; the team decides (plan §8). `score.py` writes the H50 Reversed ties as their own list either way.
- Samples are drawn by hash, never by a random number generator: rank by sha256(seed | purpose | key) and take the
  first n. Part A of the author audit (§8) reads the hash as a uniform number in (0, 1).

## 3. Judges

All three go through OpenRouter, one pinned endpoint each, zero data retention, no fallbacks. Prices are OpenRouter's
public listings of 2026-11-10.

| Judge | Model | Endpoint | Price per M tokens (in / out) |
|---|---|---|---|
| Claude | `anthropic/claude-haiku-5.5` (20261007) | amazon-bedrock | $0.10 / $0.50 |
| Gemini | `google/gemini-3.1-flash-lite` (20260507) | google-vertex/global | $0.25 / $1.50 |
| Llama | `meta-llama/llama-3.3-70b-instruct` | akashml/fp8 | $0.20 / $0.52 |

- Gemini and Llama run at temperature 0 with a fixed seed. Claude's endpoint accepts no temperature or seed, so
  none is sent.
- Gemini's thinking cannot be turned off, so it runs at the lowest level ("minimal"); its output limit leaves room
  for it (256 tokens).
- Llama runs at fp8, because no 16-bit endpoint is left at the PAP's price.
- Not used as judges: OpenAI models (GPT-4 wrote the UF labels) and Qwen models (the selector and policy family).

## 4. The prompt

The panel prompt is `config.PROMPT` in `experiment_01_judge_panel/config.py`. Only its verdicts can flip a
label. Its full text:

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

Which response better answers the instruction? Answer with the single letter A or B.
```

- **One user message.** There is no system message: every judge request carries only the filled-in prompt.
- **Rubric-free**, as the PAP commits: no rules and no criteria, only the instruction, the two responses and the
  question.
- Judges see only the prompt and the two responses: no scores, model names, ids or dataset names.
- **Fixed text.** `config.PROMPT` does not change once the panel run starts: a rerun sends the current text, so an
  edit mid-run would mix two prompts in one run.
- **Text format.** No leading or trailing whitespace (no final newline) and no carriage return. The placeholders
  `{{INSTRUCTION}}`, `{{RESPONSE_A}}` and `{{RESPONSE_B}}` appear exactly once each and are filled in one pass.
- **Forced choice** (TA): the judge answers with one letter, A or B, with no reasoning. There is no tie or abstain
  option. Output is capped at 16 tokens (256 for Gemini). A verdict is valid only if the answer, stripped of
  surrounding whitespace, is exactly A, B, A. or B. (`openrouter.verdict_from_text`). Anything else, empty content
  included, is coded X (INVALID): kept raw, final and never retried.
- **Both orders** (TA): every pair is sent twice, once with the UF-chosen answer first and once second. A judge whose
  two verdicts differ followed the position, not the content. Each judge's order consistency is the position-bias
  check.
- **Same prompt for the authors** (TA): the authors answer this prompt's question on the same instruction and
  responses, with a forced A or B (§8).
- **Wording** (TA): after the panel run, two rewordings of this prompt run on the audit pairs (§7). The check never
  changes a flip.

## 5. Flip rule and Q1

Each pair gets 6 verdicts (3 judges × 2 orders). Each verdict is coded by the UF answer it prefers, so the answer
slot (A or B) drops out.

- **Verdicts come from the raw text.** `panel.py` logs a verdict with each answer, but `audit.py`, `score.py` and
  `wording.py` recompute every verdict from the answer text in
  `runs/panel/<judge>.jsonl` with the same function, `openrouter.verdict_from_text`. A code change mid-run therefore
  cannot code two halves of the panel run differently.
- **X** is a missing verdict: an INVALID answer or a REJECTED request (§9).

| Class | Rule | Audit DPO training data | Q1 reading (H50) |
|---|---|---|---|
| Reversed | all 6 verdicts prefer UF-rejected | label flipped if the pair is in H50 (ties: `FLIP_TIES`) | panel-reversed |
| Confirmed | all 6 verdicts prefer UF-chosen | kept | actually hard (the panel backs the label) |
| Contested | anything else with no X: the judges disagree, or a judge's two orders disagree | kept | contested |
| Missing | any verdict is X (INVALID or REJECTED) | kept | contested (not unanimous); also counted on its own, with bounds |

- **Flips apply only to H50 Reversed pairs.** `score.py` writes the prompt_ids of the H50 Reversed pairs
  to `results/flips.csv`, the Audit DPO flip list, with a tie column; ties are on it only when `config.FLIP_TIES` is
  on. `results/reversed_ties.csv` lists the H50 Reversed ties either way. E20 reversals are counted, never flipped.
- No 2-of-3 flips. The rule is never relaxed after seeing the data.
- **A complete panel run only.** The panel run is complete when every job's last line is VALID, INVALID or
  REJECTED. A job with no line, or whose last line is HALT or API_ERROR, is open, and `panel.py` sends it again on
  the next run (§9). `audit.py` and `score.py` refuse while a job is open.
- **Q1:** per slice (H50 and E20), the count and share of each class with Wilson 95% CIs, over three sets of pairs:
  all pairs (the **headline**, because the PAP counts every dropped pair), non-tie pairs
  and score ties. The PAP's three-way split puts Missing with Contested ("Contested or Missing"). Missing pairs give
  bounds: the Reversed share if every Missing pair whose valid verdicts are all R were Reversed. The difference in
  reversal rate (H50 − E20) has a Newcombe CI, for all pairs and for non-tie pairs, with bounds for the Missing pairs.
- **Length baseline:** the share of Reversed pairs where UF-rejected is the longer answer, next to its base rate:
  47.7% of H50 non-tie pairs of unequal length (the base rate `score.py` reports) [verified]. Every judge
  figure is shown next to the "pick the longer answer" baseline.
- **Invalid answers:** final parse codes per judge and slice.
- **Not built: the reference-answer check** (the panel's pick against reference answers). FalseQA records carry none
  ("None" in all 2,339) [verified], and FLAN's references need a matching rule that does not exist yet. Open question
  (plan §8).
- **Wording in results:** say *panel-reversed*, not *mislabeled*, unless the author audit agrees (§8).

## 6. Agreement and aggregation (CS329H Lectures 14 and 16; CS 321M Lecture 7)

### 6.1 Why unanimity

- **Unambiguous choice** (Lecture 14, `bernheim2009beyond`): treat each judge × order as a *frame* and act only where
  every frame agrees. "Frames don't get averaged — they get a veto." Pairs the frames disagree on are contested.
- **Social choice** (Lecture 16): the rule has the shape "f1 (θ̂) > a only if every rater reports above a". The label
  moves only if every report says "flip". One biased judge can block a flip but cannot cause one.
- **Shared bias still gets through.** Unanimity does not block a bias all three judges share, and their errors can
  be correlated. Length is the main shared bias to watch. The author audit is the check.

### 6.2 Measuring agreement

- **Raw agreement is inflated.** Two raters who each say "A" 80% of the time, regardless of content, agree
  0.8² + 0.2² = 68% of the time (Lecture 14). Always report a chance-corrected measure next to it.
- **Fleiss' κ** (`fleiss1971measuring`) is the PAP's measure.
- **Krippendorff's α** (nominal; `krippendorff2004content`) is the TA's suggestion, and it handles missing verdicts.
  Lecture 14: "α ≥ 0.80 to rely on the data, α ≥ 0.667 for tentative conclusions."
- **Gwet's AC1** (`gwet2008computing`): CS 321M Lecture 7 lists it as often the better choice for nominal labels with
  three or more raters (p. 54). κ over-corrects when one label dominates (the prevalence paradox, p. 56), which is
  likely in E20, where most verdicts should back the label.
- **Judges** (`score.py`, `results/agreement.json`): each judge's order consistency (position bias),
  pairwise agreement between judges, and κ, α and AC1 across the three judges, on verdicts coded by the UF answer they
  prefer. The file states the exact coding next to the numbers. These are the PAP's "judge agreement rates for Audit
  DPO" (§3.6).
- **Authors and judges** (`score.py`), each with a pair-level bootstrap 95% interval (2,000 resamples, seeded from
  the study seed): κ, α and AC1 across the three authors; across the authors and the three judges, where a judge
  counts only when its two orders agree; and across the authors and the six judge × order runs. Also Cohen's κ and raw
  agreement of the author majority with each judge, and the TA's precision (§8).

## 7. Wording check (after the panel run)

It measures how much prompt perturbations matter here. It only reports: it never changes a flip or the flip rule.

- **When:** after the authors' sheets are back and the panel run is scored (§9, step 5). `wording.py` refuses
  until all three label files are back.
- **Pairs:** the audit pairs only (Parts F and A of §8, each pair once).
- **Prompts:** two rewordings of the panel prompt, in `config.REWORDINGS`. Their texts are not written yet; the
  team approves them before the run, and `wording.py` refuses while fewer than two are set. They follow the text
  rules of §4 and are sent the same way: one user message, forced A or B.
- **Calls:** each audit pair × 2 rewordings × 3 judges × 2 orders, at most 1,200 calls, sent like the panel run
  (§9) to `runs/wording/<judge>.jsonl`, each line with its prompt name, up to `config.WORDING_BUDGET_USD` ($1).
- **Report:** Krippendorff's α across prompts, with each prompt as a rater: the panel prompt (its panel-run verdicts
  on these pairs) and the two rewordings, on verdicts coded by the UF answer they prefer. Also each wording's agreement
  with the author-majority label. Both go to `results/wording.json`.

## 8. Author audit

### 8.1 Sample, blinding and sheets

- **Size:** 100 draws, 50 in Part F and 50 in Part A; Part A takes Part F's shortfall (below). All three authors
  label every pair (Fleiss' κ needs that). A pair drawn in both parts is labelled once. A few hours each; no
  crowdworkers.
- **Draw:** `audit.py` draws both parts by code right after the panel run completes, without printing any panel
  result. Each part hashes with its own purpose, so the two draws are independent.
- **Part F (flip check):** 50 pairs drawn uniformly by hash rank from the R H50 Reversed pairs (the flip list while
  `config.FLIP_TIES` is on). If R is below 50, Part F takes all R pairs. Its inclusion probability is
  π_F,i = min(50, R) / R for an H50 Reversed pair (1 when R is below 50) and 0 for any other pair.
- **Part A (active):** n_A pairs from all of H50 by sequential Poisson sampling on the hash, so pairs the judges split
  on are drawn more often. n_A = 100 − min(50, R): 50, plus Part F's shortfall when R is below 50.
  - f_i = the share of pair i's valid panel verdicts that prefer UF-rejected (0.5 if none is valid);
  - s_i = √(f_i (1 − f_i));
  - size λ_i = 0.8 + 0.2 · s_i / mean(s), the mean taken over H50;
  - u_i = the pair's hash read as a uniform number in (0, 1);
  - take the n_A pairs with the smallest u_i / λ_i.

  Its inclusion probability is π_A,i ≈ min(1, n_A λ_i / Σλ), the sum taken over H50. The floor of 0.8 was set by
  simulation on a synthetic H50 before the panel run (`tests/test_active_ppi.py`): plain PPI intervals covered 93.3% with
  a floor of 0.5 and 95.1% with 0.8 [verified].
- **Combined inclusion probability:** π_i = 1 − (1 − π_F,i)(1 − π_A,i).
- **Blind** (TA): all three authors finish labelling before anyone sees panel results. In practice: when
  `panel.py` completes the panel run, run `audit.py` first. Until all three label files are back, nobody opens the
  files in `runs/panel/`. `score.py` and `wording.py` refuse until every author's `runs/audit/labels/<author>.csv`
  has A or B on every row. `panel.py` prints no verdict. `audit.py` prints and writes no panel result, and its error
  messages name no sample part and no class count.
- **Sheets:** three identical CSVs, `sheets/ivan.csv`, `sheets/keshav.csv` and `sheets/wen.csv`, with the columns
  `id`, `instruction`, `response_A`, `response_B` and an empty `label`. Each pair has one A/B order, drawn at random
  and shared by all three authors. Ids and orders are drawn with Python's `secrets` and kept only in `key/key.csv`
  (`id`, `item_key`, `part`, `pi`, `f`, `tie`, `order`), so they cannot be recomputed from the public seed. The key
  is a separate folder. Each author saves the filled sheet as `labels/<author>.csv` in the audit folder.
- **Task** (TA): the "Author audit" section of `experiment_01_judge_panel/README.md` gives the rules. The question
  is the panel prompt's (§4), "Which response better answers the instruction?", answered A or B, with no tie or
  abstain option; `score.py` refuses a blank or any other label. No AI tools while labelling.

### 8.2 Estimation (analysis plan)

PPI and active sampling go beyond the PAP. Sources: CS329H Lecture 14 (PPI and Active PPI slides); Angelopoulos,
Duchi and Zrnic 2023 (PPI++); Zrnic and Candès, ICML 2024 (`zrnic2024active`).

- Y_i = 1 if the author majority prefers UF-rejected, 0 otherwise.
- **Target θ:** the share of H50 pairs whose author-majority label prefers UF-rejected. Headline: all H50 pairs
  (N = 30,339). Secondary: the non-tie H50 pairs (N = 25,288), with every mean and sum taken over them only.
- **Estimator:** θ̂(l) = l · mean_H50(f) + (1/N) · Σ over labelled i of (Y_i − l f_i) / π_i.
- **Three values of l:** l = 1 (PPI, the headline), l = 0 (humans only) and l*, the l that minimises the estimated
  variance (PPI++): l* = Σ w_i f_i Y_i / Σ w_i f_i² over labelled i, with w_i = (1 − π_i) / π_i².
- **Variance** (Poisson-sampling Horvitz-Thompson): V̂(l) = (1/N²) · Σ over labelled i of
  (1 − π_i) (Y_i − l f_i)² / π_i². The 95% normal interval is θ̂(l) ± 1.96 √V̂(l).
- **Uniform comparison:** the interval width a uniform random sample of the same size would have given, estimated
  from the labelled pairs.
- **TA's precision:** the share of Part F where the author majority prefers UF-rejected, with a Wilson 95% CI, next to
  the "pick the longer" rule on the same pairs and the share of them where UF-rejected is longer.

### 8.3 Reported

`score.py` refuses until every label is back, and if a pair's f in the panel run differs from the key. It
writes `results/audit.json` and `results/audit_pairs.csv` and reports:

- the agreement measures of §6.2, among the authors and with the judges;
- the author-majority label of each pair;
- the TA's precision;
- θ̂(0), θ̂(1) and θ̂(l*) for both targets, with their intervals and the uniform comparison;
- agreement with the panel in each part, next to the "pick the longer" rule.

**Wording rule:** write *mislabeled* only if the lower end of the precision's 95% CI is above 0.5. With the 50 pairs
of Part F that takes at least 32 agreements; 35 of 50 gives 56–81% [verified]. Otherwise write *panel-reversed*.
Report the interval either way.

## 9. Running the panel

Run each step from the repo root; no step takes arguments. The run folders are `runs/panel/`, `runs/audit/` and
`runs/wording/` (`PANEL_DIR`, `AUDIT_DIR` and `WORDING_DIR` in `config.py`). The only go-ahead file is the label
sheet: `score.py` and `wording.py` wait for all three.

```bash
nice .venv/bin/python -B -m experiment_01_judge_panel.panel     # 1, paid
nice .venv/bin/python -B -m experiment_01_judge_panel.audit     # 2
# 3: the authors label their sheets
nice .venv/bin/python -B -m experiment_01_judge_panel.score     # 4
nice .venv/bin/python -B -m experiment_01_judge_panel.wording   # 5, paid
```

| Step | Module | What it does |
|---|---|---|
| 1 | `panel` (**paid**) | Sends every H50 and E20 pair to the three judges in both orders; run it again until the panel run is complete (§5) |
| 2 | `audit` | Draws Parts F and A from the complete panel run and writes the sheets and the key to `runs/audit/`; prints no panel result |
| 3 | the authors | Each author labels their sheet alone and saves it as `labels/<author>.csv` in the audit folder (§8.1) |
| 4 | `score` | Scores the panel run and the author audit once every label is A or B (§5, §6, §8) |
| 5 | `wording` (**paid**) | Sends the two rewordings on the audit pairs (§7); run it again until every job is final, then it scores them |

- **Jobs.** A job is one pair in one order (`config.ORDERS`; `CHOSEN_FIRST` puts UF-chosen in slot A), sent to each
  judge: 42,474 pairs × 2 orders × 3 judges = 254,844 calls. Each call is one user message from `config.PROMPT`, with
  no system message, to the judge's pinned endpoint: no fallbacks, zero data retention, `data_collection: deny`, the
  pinned `max_price`, usage included and the judge's sampling, reasoning and logprobs settings (§3).
  `config.WORKERS` calls run at once.
- **One file per judge.** `runs/panel/<judge>.jsonl` (`claude`, `gemini`, `llama`) has one line per attempt, flushed
  and fsynced: `item_key`, `order`, `attempt`, `t_utc`, `code`, `verdict`, `text`, `cost_usd`, `usage`,
  `served_model`, `served_provider`, `http_status`, `error` and `response` (the raw reply body). These files are the
  checkpoints.
- **Rerun to continue.** On every start, `panel.py` reads the three files and sends only the jobs whose last
  line is not final. Ctrl-C stops it: the calls in flight finish and are logged, and the next run continues from the
  files.
- **Final codes.** Every attempt gets one code; a job's last line decides whether it is done.

  | Code | Meaning | Then |
  |---|---|---|
  | VALID | the answer is A, B, A. or B. | final; never sent again |
  | INVALID | any other answer, empty content included | final; never sent again; verdict X |
  | REJECTED | HTTP 400, 413 or 422: the request itself is refused | final; never sent again; verdict X |
  | HALT | the served model or provider is not the pin (including a reply with no model), HTTP 401, 402, 403 or 404, or any status not listed here | stops the run; sent again on the next run |
  | API_ERROR | HTTP 408, 429 or 5xx, a transport error, or an HTTP 200 reply from the pinned model with no choices or an error in its choice | retried with backoff up to `config.MAX_ATTEMPTS` times, then left for the next run |

- **Budget.** Before each call, `panel.py` adds up `cost_usd` over the three files and stops once the total
  reaches `config.BUDGET_USD` ($80, the PAP's API budget, §3.5.2). `cost_usd` is the cost OpenRouter reports, else the
  reply's tokens at the pinned prices, else 0 (a transport error). Calls in flight when the budget is reached still
  finish, so the spend can pass the budget by at most `config.WORKERS` calls. The same limit is set on the OpenRouter
  key, which also stops any spend the files miss. The wording check stops at `config.WORDING_BUDGET_USD` ($1).
- **Status.** At start and at stop, `panel.py` prints one line per judge: jobs done of all, the count of each
  last code, and the spend so far. The stop lines start with the reason: `complete`, `budget`, `halt`,
  `interrupted`, `error` or `incomplete` (jobs left on API errors). No line holds a verdict.
- **Run outputs** stay in `runs/`. `audit.py` writes `sheets/` (the three identical blinded CSVs) and `key/` (the
  key) to `runs/audit/`, and the authors add `labels/`. `score.py` writes the per-pair table `pairs.csv` to
  `runs/panel/`.
- **Results** are small CSV and JSON files in `experiment_01_judge_panel/results/`, tracked in git and the same
  bytes on every rerun: `q1.json`, `flips.csv`, `reversed_ties.csv`, `agreement.json`, `length_baseline.json`,
  `final_codes.csv`, `wording.json`, `audit.json` and `audit_pairs.csv`. `make reproduce` recomputes these files from
  `runs/` once `q1.json` exists (`wording.json` once it exists), writes nothing, and fails if any differs from its
  copy in `results/` or is missing.
- **Keys:** read from `/etc/secrets/` or the environment at run time. Never printed, logged or written to files; a
  line that holds the key is refused.
