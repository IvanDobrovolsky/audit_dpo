# Judge-panel protocol

Audit DPO (PAP §3.3) labels pairs with a panel of three LLM judges. The panel's settings (pins, hashes, counts) live
in `experiment_01_judge_panel/config.yaml` (blocks `judges`, `panel_prompts` and `judge_panel`). The dataset pins, the
seed and the frame counts live in `audit_dpo/constants.yaml`. The code is `experiment_01_judge_panel/judge_panel.py`
and the `panel/` package next to it.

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
| PAP §3.5.2 | About $80 of API cost; the census cap is $80 | §9 |
| TA | "use the same prompt for both the LLM judges and the human annotators"; label "before you see any judge results so it's actually blind" | §4, §8 |
| TA | "Prompt perturbations matter a lot for LLMs": two rewordings on the audit pairs, report only | §7 |
| TA | "Force the LLMs to choose a winning or losing option rather than abstaining, and test position bias" by swapping the order | §4 |
| TA | "use a lot of different metrics", Krippendorff's α among them, and precision: "when the jury unanimously says a label is wrong, how often do humans agree?" | §6, §8 |
| Review | Report-only splits of the results, the "pick the longer" baseline next to every accuracy figure, invalid counts, and "panel-reversed" rather than "mislabeled" | §5, §8 |
| Review | 50 reversed pairs in the author audit (Part F), κ plus α and AC1 | §8 |
| Lecture 14 | An active sample (Part A) and prediction-powered inference for the share of H50 the authors reverse | §8 |

TA: the course TA's advice on Ed (2026-11-08). Review: the team's prompt review
(`runs/prompt-review-2026-11-22/report.md`). Lecture 14: CS329H Lecture 14, the PPI and Active PPI slides.

## 2. Data

- UltraFeedback-binarized (UF) `train_prefs` and Selective DPO's released Qwen2.5-7B `learning_order`, at the pinned
  revisions (SHA-256 checked on load).
- 61,135 rows. The 22 rows of 11 duplicated prompt_ids are dropped, and the join with the ordering gives
  **N = 60,679** [verified]. Pairs are sorted by (learning_order, prompt_id); higher = harder.
- **H50** = the hardest 30,339 pairs, the half Selective DPO drops: 25,288 non-tie pairs and 5,051 score ties
  [verified].
- **E20** = the easiest 12,135 pairs, the PAP's "easiest pairs" and the Q1 comparison: 11,364 non-tie pairs and 771
  score ties [verified].
- **Census** = H50 + E20 = **42,474 pairs** [verified].
- **Score ties** (score_chosen = score_rejected; 16.6% of H50 [verified]): GPT-4 gave both answers the same overall
  score, so UF-binarized set the chosen/rejected direction arbitrarily, and DPO trains on that direction. Ties are
  judged and classified like every other pair. `judge_panel.flip_ties` decides whether a panel-reversed H50 tie is
  flipped. It is `true`, because the PAP's flip rule has no tie exception. Keeping tie labels would be a deviation
  from the PAP; the team decides (plan §8). `score` writes the H50 Reversed ties as their own list either way.
- **Annotations for the splits** (§5): `build` reads the pinned raw UltraFeedback files to give each pair its source
  (flan, sharegpt, evol_instruct, ultrachat, false_qa), task or chat (`audit_dpo/uf_source.py`), and UF's
  fine-grained score of each answer: the mean of its four aspect ratings, N/A left out [verified on the first 3,001
  records of each raw file]. Every census pair is found; 33 of the 84,948 census answers have no unique rating and are
  left empty [verified]. None of this reaches a judge.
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

The census prompt is `experiment_01_judge_panel/prompts/pairwise_main.txt`, the folder's only file. Only
its verdicts can flip a label. Its full text:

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
- **Fixed file.** The file never changes; a new census wording would get a new file and a new pin. Its SHA-256 is
  pinned in `experiment_01_judge_panel/config.yaml` (`panel_prompts`). `panel/prompts.py` loads the file, checks its
  hash against the pin and checks the placeholders; `tests/test_prompts.py` tests this.
- **File format.** No leading or trailing whitespace (no final newline) and no carriage return, so the pinned hash
  is the hash of the exact template text. The placeholders `{{INSTRUCTION}}`, `{{RESPONSE_A}}` and `{{RESPONSE_B}}`
  appear exactly once each and are filled in one pass.
- **Forced choice** (TA): the judge answers with one letter, A or B, with no reasoning. There is no tie or abstain
  option. Output is capped at 16 tokens (256 for Gemini). There are no retries for content: a missing, unparseable or
  cut-off answer is coded X, and so is an answer that comes back with empty content.
- **Both orders** (TA): every pair is sent twice, once with the UF-chosen answer first and once second. A judge whose
  two verdicts differ followed the position, not the content. Each judge's order consistency is the position-bias
  check.
- **Same prompt for the authors** (TA): the audit instructions show this prompt verbatim, and the sheets ask its
  question, with a forced A or B (§8).
- **Wording** (TA): after the census, two rewordings of this prompt run on the audit pairs (§7). The check never
  changes a flip.

## 5. Flip rule, Q1 and the report-only splits

Each pair gets 6 verdicts (3 judges × 2 orders). Each verdict is coded by the UF answer it prefers, so the answer
slot (A or B) drops out.

| Class | Rule | Audit DPO training data | Q1 reading (H50) |
|---|---|---|---|
| Reversed | all 6 verdicts prefer UF-rejected | label flipped if the pair is in H50 (ties: `flip_ties`) | panel-reversed |
| Confirmed | all 6 verdicts prefer UF-chosen | kept | actually hard (the panel backs the label) |
| Contested | anything else with no X: the judges disagree, or a judge's two orders disagree | kept | contested |
| Missing | any verdict is X | kept | contested (not unanimous); also counted on its own, with bounds |

- **Flips apply only to H50 Reversed pairs.** `score` writes the prompt_ids of the H50 Reversed pairs to
  `flips.csv`, the Audit DPO flip list, with a tie column; ties are on it only when `flip_ties` is on.
  `reversed_ties.csv` lists the H50 Reversed ties either way. E20 reversals are counted, never flipped.
- No 2-of-3 flips. The rule is never relaxed after seeing the data.
- **A complete census only.** A census is complete when no request is open: every request has a final record and
  none is coded HALT or API_ERROR (`run` sends those again on resume). `score` writes `flips.csv` only for a complete
  census; otherwise the list is `flips_INCOMPLETE.csv`, `summary.json` says `"complete": false`, and `score` exits
  with an error. If API_ERROR finals remain after a resume, `--accept-api-errors` counts them as missing verdicts;
  its use is recorded.
- **Q1:** per slice (H50 and E20), the count and share of each class with Wilson 95% CIs, over three sets of pairs:
  all pairs (the **headline**, because the PAP counts every dropped pair), non-tie pairs
  and score ties. The PAP's three-way split puts Missing with Contested ("Contested or Missing"). Missing pairs give
  bounds: the Reversed share if every Missing pair whose valid verdicts are all R were Reversed. The difference in
  reversal rate (H50 − E20) has a Newcombe CI, for all pairs and for non-tie pairs, with bounds for the Missing pairs.
- **Length baseline:** the share of Reversed pairs where UF-rejected is the longer answer, next to its base rate:
  47.7% of H50 non-tie pairs of unequal length (the base rate `score` reports) [verified]. Every judge figure is shown next to the "pick the longer answer" baseline.
- **Invalid answers:** final parse codes per judge and slice.
- **Report-only splits**, fixed before the run. `score` writes the class counts and the Reversed share (Wilson CI)
  per level of each split, in H50 and in E20, to `splits.csv`. None of them changes a flip.

  | Split | Levels | Before the run, H50 non-tie pairs [verified] |
  |---|---|---|
  | UF score gap (score_chosen − score_rejected) | 0 (tie), (0, 1], (1, 2], (2, 4], above 4 | 49.9% have a gap of 1 or less |
  | Longer answer | UF-chosen longer, UF-rejected longer, same length | UF-rejected longer in 47.4% (47.7% of unequal-length pairs) |
  | Source and task/chat | the raw UF file; task = flan or false_qa | FLAN and FalseQA are 45.4% of all H50 pairs |
  | UF's own aspect ratings | fine-grained scores agree with the label, reverse it, are equal, or are missing | reverse it in 26.3% (E20: 4.9%; the half Selective DPO keeps: 8.6%) |

  The aspect split applies Lecture 14's "Act only on pairs where rating and ranking agree" as a split, not a rule.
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
- **Judges** (`score`): each judge's order consistency (position bias), pairwise agreement between judges, and κ, α
  and AC1 across the three judges, on verdicts coded by the UF answer they prefer. `score` states the exact coding
  next to each number. These are the PAP's "judge agreement rates for Audit DPO" (§3.6).
- **Authors and judges** (`audit-score`), each with a pair-level bootstrap 95% interval (2,000 resamples, seeded from
  the study seed): κ, α and AC1 across the three authors; across the authors and the three judges, where a judge
  counts only when its two orders agree; and across the authors and the six judge × order runs. Also Cohen's κ and raw
  agreement of the author majority with each judge, and the TA's precision (§8).

## 7. Wording check (after the census)

It measures how much prompt perturbations matter here. It only reports: it never changes a flip or the flip rule.

- **When:** after the authors' sheets are back and the census is scored (§9, step 6).
- **Pairs:** the audit pairs only (Parts F and A of §8, each pair once).
- **Prompts:** two rewordings of the census prompt. Their texts are not written yet; the team approves them before
  the run. They follow the file rules of §4 and are sent the same way: one user message, forced A or B.
- **Calls:** each audit pair × 2 rewordings × 3 judges × 2 orders, at most 1,200 calls.
- **Report:** Krippendorff's α across prompts, with each prompt as a rater: the census prompt (its census verdicts on
  these pairs) and the two rewordings, on verdicts coded by the UF answer they prefer. Also each wording's agreement
  with the author-majority label.

## 8. Author audit

### 8.1 Sample, blinding and sheets

- **Size:** 100 pairs in two parts of 50, and all three authors label every pair (Fleiss' κ needs that). A pair drawn
  in both parts is labelled once. A few hours each; no crowdworkers.
- **Draw:** `audit-sheet` draws both parts by code right after the census completes, without printing any census
  result. Each part hashes with its own purpose, so the two draws are independent.
- **Part F (flip check):** 50 pairs drawn uniformly by hash rank from the R H50 Reversed pairs (the flip list while
  `flip_ties` is on). Its inclusion probability is π_F,i = 50 / R for an H50 Reversed pair and 0 for any other pair.
- **Part A (active):** 50 pairs from all of H50 by sequential Poisson sampling on the hash, so pairs the judges split
  on are drawn more often:
  - f_i = the share of pair i's valid census verdicts that prefer UF-rejected (0.5 if none is valid);
  - s_i = √(f_i (1 − f_i));
  - size λ_i = 0.5 + 0.5 · s_i / mean(s), the mean taken over H50;
  - u_i = the pair's hash read as a uniform number in (0, 1);
  - take the 50 pairs with the smallest u_i / λ_i.

  Its inclusion probability is π_A,i ≈ min(1, 50 λ_i / Σλ), the sum taken over H50.
- **Combined inclusion probability:** π_i = 1 − (1 − π_F,i)(1 − π_A,i).
- **Blind** (TA): all three authors finish labelling before anyone sees census results. In practice: when `run`
  finishes, run `audit-sheet` first. Until all three sheets are back, nobody runs `score --unblind` on the census,
  builds the wording check or opens `raw.jsonl`. `score` on the census refuses without `--unblind` and records that
  it was passed. `audit-sheet` prints and writes no census result, and its error messages name no sample part and no
  class count.
- **Sheet:** one CSV per author with an opaque id, the prompt, response A, response B and an empty label column.
  Each author gets their own A/B order. Ids and orders are hashed with a secret salt that is kept only in `key/`, so
  they cannot be recomputed from the public seed. The key that maps ids and slots back to pairs is a separate folder.
- **Task** (TA): `INSTRUCTIONS.txt` shows the census prompt (§4) verbatim. The question is "Which response better
  answers the instruction?", answered A or B, with no tie or abstain option; `audit-score` refuses a blank label
  unless `--allow-blank` is passed (and recorded). No AI tools while labelling; the instructions say so.

### 8.2 Estimation (analysis plan)

PPI and active sampling go beyond the PAP. Sources: CS329H Lecture 14 (PPI and Active PPI slides); Angelopoulos,
Duchi and Zrnic 2023 (PPI++); Zrnic and Candès, ICML 2024 (`zrnic2024active`).

- Y_i = 1 if the author majority prefers UF-rejected, 0 otherwise.
- **Target θ:** the share of H50 pairs whose author-majority label prefers UF-rejected. Headline: all H50 pairs
  (N = 30,339). Secondary: the non-tie H50 pairs (N = 25,288), with every mean and sum taken over them only.
- **Estimator:** θ̂(l) = l · mean_H50(f) + (1/N) · Σ over labelled i of (Y_i − l f_i) / π_i.
- **Three values of l:** l = 0 (humans only), l = 1 (PPI) and l*, the l that minimises the estimated variance
  (PPI++): l* = Σ w_i f_i Y_i / Σ w_i f_i² over labelled i, with w_i = (1 − π_i) / π_i².
- **Variance** (Poisson-sampling Horvitz-Thompson): V̂(l) = (1/N²) · Σ over labelled i of
  (1 − π_i) (Y_i − l f_i)² / π_i². The 95% normal interval is θ̂(l) ± 1.96 √V̂(l).
- **Uniform comparison:** the interval width a uniform random sample of the same size would have given, estimated
  from the labelled pairs.
- **TA's precision:** the share of Part F where the author majority prefers UF-rejected, with a Wilson 95% CI, next to
  the "pick the longer" rule on the same pairs and the share of them where UF-rejected is longer.

### 8.3 Reported

`audit-score` refuses if the census raw log changed after the draw. It reports:

- the agreement measures of §6.2, among the authors and with the judges;
- the author-majority label of each pair;
- the TA's precision;
- θ̂(0), θ̂(1) and θ̂(l*) for both targets, with their intervals and the uniform comparison;
- agreement with the panel in each part, next to the "pick the longer" rule.

**Wording rule:** write *mislabeled* only if the lower end of the precision's 95% CI is above 0.5. With the 50 pairs
of Part F that takes at least 32 agreements; 35 of 50 gives 56–81% [verified]. Otherwise write *panel-reversed*.
Report the interval either way.

## 9. Running it

Every command is `nice .venv/bin/python experiment_01_judge_panel/judge_panel.py <command>`.

| Step | Command |
|---|---|
| 1. Build the census | `build --set census --run-id <id>` |
| 2. Run it (**paid**, cap $80, approval file) | `run --run-id <id> --cap 80 --approval <approval.json> --i-understand-this-spends-money` |
| 3. Draw Parts F and A from the census and write the audit sheets; no census result is printed | `audit-sheet --census-run-id <id> --run-id <audit id>` |
| 4. The three authors label their sheets (§8) | |
| 5. Score the census, once all three sheets are back | `score --run-id <id> --unblind` |
| 6. Wording check (§7), once the team approves the two rewordings: build it on the audit pairs, then `run` (**paid**) and `score` on it | `build --set wording --run-id <wording id>` |
| 7. Score the audit | `audit-score --run-id <audit id> --labels <dir with the three filled CSVs>` |

- **`build`** writes `items.csv`, `requests.jsonl`, `manifest.json` and `approval_template.json` to `runs/<id>/`.
  The manifest holds the git commit, the dirty flag, the code files that are not committed as they are, the hashes
  of the prompt, both config files (`config.yaml`, `audit_dpo/constants.yaml`) and the code, the pins, the counts and
  a cost estimate (point and worst case). Run ids are letters, digits, `.`, `-` and `_` only.
- **Approval file.** A paid `run` needs a JSON file from the team, filled in from `approval_template.json`: it names
  the run, the approved cap, the requests hash from `runs/<id>/manifest.json`, who approved it and when it expires.
- **`run`** refuses: without the spend flag; on a cap that is not a finite number above 0; when the build or the
  current tree has a code file that is untracked or differs from the commit; on a manifest that no longer matches;
  on a cap above the approved cap; on a missing, malformed or expired approval file; and while another paid run is
  active (`runs/paid-run.lock`). Every call is pinned and logged raw. The ledger reserves the worst case per call and
  stops before the cap and at the approval's expiry. Creating `runs/KILL` (or `runs/<id>/KILL`) stops the run. A
  stopped run resumes: `run` skips requests with a final answer; final records coded HALT or API_ERROR are sent
  again.
- **`score`** writes to `runs/<id>/score/` and prints short summaries. For the census: a per-pair table, the Q1
  table, judge agreement, the length baseline, invalid answers per judge, `splits.csv`, the flip list (`flips.csv`
  or `flips_INCOMPLETE.csv`) and `reversed_ties.csv` (§5, §6). For a wording run: the report of §7. `score --check`
  recomputes into a temporary folder and fails on any difference from the saved files (`scored_utc` and the code
  hashes aside).
- **`audit-sheet`** draws Parts F and A (§8) and writes `sheets/` (one blinded CSV per author), `INSTRUCTIONS.txt`,
  `key/` (the key and the secret salt) and `manifest.json` to the audit folder; `audit-score` adds `score/`.
- **Outputs** all go to `runs/<id>/`. Besides the `build` files, `run` writes `raw.jsonl`,
  `ledger.jsonl`, `sessions.jsonl` and `run_summary.json`. `raw.jsonl` has one line per attempt: the response body,
  the SHA-256 of the request body (rebuilt from the pinned data and checked against `requests.jsonl`), allow-listed
  response headers only, the provider and model returned, usage, timestamps and the parsed verdict.
- **Size:** 42,474 pairs × 3 judges × 2 orders = 254,844 calls for the census; at most 1,200 for the wording check.
- **Cost and caps.** The PAP budgets about $80 (§3.5.2), and the census cap is $80. The worst case in the manifest
  only adds up the ledger's per-call reservations (one token per byte plus the full output limit on every call); it
  is not a forecast. The wording check has its own cap and approval file. The approval template shows the guide caps
  in `judge_panel.run.budget_usd` (`config.yaml`); the team sets each cap. A run that reaches its cap stops and
  resumes after a new approval.
- **Keys:** read from `/etc/secrets/` or the environment at run time. Never printed, logged or written to files.
