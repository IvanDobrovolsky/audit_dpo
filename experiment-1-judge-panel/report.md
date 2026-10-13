# Experiment 1: judge panel

An instrument test of the three-judge panel, run on 2026-10-04. It asks whether the panel gives valid, stable and
cheap verdicts, and gives a first look at how often it reverses UltraFeedback (UF) labels among the pairs that
Selective DPO discards as too hard. It is **exploratory**. The protocol and sample were frozen locally before the
first paid call (hashes below) but not publicly registered, and it does not replace the registered judge-panel
calibration in [`docs/protocol.md`](docs/protocol.md). Experiment 1 already judged 517 items of that
calibration's hash-ranked sample, so the calibration needs a fresh seed. That decision is still open.

Everything here can be recomputed from the archived raw logs without API calls (see [Reproduce](#reproduce)).

## What was run

### Panel run (2026-10-04, 21:58–22:10 PT; spend $1.72 against a $6.00 cap)

| | |
|---|---|
| Judges | **J1** `mistralai/mistral-small-3.2-24b-instruct` (OpenRouter → Parasail, BF16); **J2** `anthropic/claude-haiku-4.5` (OpenRouter → provider `anthropic`); **J3** `meta-llama/llama-3.3-70b-instruct` (OpenRouter → Novita, BF16). Pinned providers, `allow_fallbacks: false`, `data_collection: deny` |
| Decoding | temperature 0, `max_tokens` 16; OpenRouter seed 20261002 and top-20 logprobs requested for J1 and J3 only (the Anthropic route supports neither) |
| Prompt | frozen pairwise template and system prompt, [`code/prompts/uf4_pairwise_v1.0/`](code/prompts/uf4_pairwise_v1.0/) (`user_pairwise.txt`, `system.txt`; both hashes match the freeze record) |
| Frame | UF-binarized `train_prefs` joined one-to-one with Selective DPO's released Qwen2.5-7B `learning_order`: N = 60,679 pairs. E20 = easiest 20%, H20 = hardest 20% (12,135 each) |
| UF sample | 200 H20 non-tie + 200 E20 non-tie pairs, hash-ranked (no RNG; seed string `dpo-margin-audit\|phase0\|v1`). The next 200 per stratum are a reserve (not sent) |
| Calibration items | RewardBench 2 (RB2): 75 Focus + 75 Math, one hash-chosen incorrect response per item |
| Orders | each item in both orders: `o1` puts the reference (UF-chosen or the RB2 correct answer) in slot A, `o2` in slot B |
| Volume | 550 items drawn, 33 removed by the delimiter filter (deviation 8), so 517 items × 2 orders × 3 judges = **3,102 judgements**, all ending HTTP 200 |

### Cross-check (same evening, 22:38–22:44 PT; spend $1.98 against its own $2.00 cap)

Designed after the panel results were seen, so it is a diagnostic, not a pre-planned test.

- **Retest (part R).** The original three judges, same prompts, temperature 0, on 50 H20 items (25 panel-Reversed,
  25 order-inconsistent), both orders. Run about 30 minutes after the panel run, so it measures short-interval
  reproducibility, not the protocol's ≥ 24 h retest.
- **Other models (part M).** Four further models judged 150 items in both orders: all 49 panel-Reversed H20 items,
  50 order-inconsistent H20 items, 25 Confirmed H20 items and 26 Confirmed E20 items (hash-chosen). All went through
  OpenRouter with pinned providers:

| Label | Model | Provider | Settings |
|---|---|---|---|
| SONNET5 | `anthropic/claude-sonnet-5` | Anthropic | reasoning off; temperature not sent (the model ignores it) |
| GPT41 | `openai/gpt-4.1` | OpenAI | temperature 0, seed. Same family as UF's labeller (GPT-4), so diagnostic only |
| GEMFL | `google/gemini-3.1-flash-lite` | Google AI Studio | temperature 0, seed, reasoning effort "minimal", `max_tokens` 512 |
| GLMAIR | `z-ai/glm-4.5-air` | Novita, BF16 | temperature 0, seed, reasoning off |

## Definitions

Per judge and pair: **C** = picks the reference in both orders, **R** = picks the other response in both orders,
**S** = the two orders disagree, **X** = invalid output or API error. Strata over the six verdicts (3 judges × 2
orders):

| Stratum | Rule |
|---|---|
| Reversed | all six R (the panel unanimously prefers UF-rejected) |
| Confirmed | all six C |
| Judges disagree (AJ) | every judge order-consistent, but judges differ |
| Order-inconsistent (AO) | at least one judge S |
| Missing (AM) | any X |

Gate statistics (protocol thresholds from the v1 draft in force on 2026-10-04):
- **A1 validity**: share of HTTP-200 calls with a parseable A/B verdict.
- **A2 position-following (PF)**: share of items where a judge gave the same letter in both orders, on RB2 and on
  E20 separately. Direction = (AA − BB)/(AA + BB): −1 means it always followed slot B, +1 slot A.
- **B1 competence (CC)**: share of RB2 items correct in **both** orders.

Intervals are Wilson 95%; the H20 − E20 difference uses the Newcombe hybrid score interval. "Reversed" means
*panel-reversed*. Calling it a labeller error needs the human near-tie gate (B2) and pointwise scoring, neither of
which has run.

## Results

Source: [`results/panel_summary.md`](results/panel_summary.md), [`results/panel_metrics.json`](results/panel_metrics.json),
[`results/crosscheck_summary.md`](results/crosscheck_summary.md).

### Headline: UF strata (non-tie pairs)

| Stratum | H20, hardest 20% (n = 199) | E20, easiest 20% (n = 197) |
|---|---|---|
| **Reversed** | **24.6% [19.2, 31.1]** (49) | **0.0% [0.0, 1.9]** (0) |
| Confirmed | 23.1% [17.8, 29.4] (46) | 78.2% [71.9, 83.4] (154) |
| Order-inconsistent (AO) | 46.7% (93) | 19.3% (38) |
| Judges disagree (AJ) | 3.5% (7) | 2.0% (4) |
| Missing (AM) | 2.0% (4) | 0.5% (1) |

- **Difference in Reversed, H20 − E20: +24.6 pp [18.8, 31.1].**
- Reversed among non-missing pairs: H20 25.1% [19.6, 31.7] (49/195); E20 0.0% [0.0, 1.9] (0/196).
- **Length:** in 81.6% [68.6, 90.0] (40/49) of the H20 reversals, the UF-rejected response (the one the panel
  prefers) is the longer one. Across all sampled H20 pairs, UF-rejected is longer in 48.2% (E20: 24.9%).
- **K3 forecast** (decided on the full panel, not here): the rule needs a non-tie reversal rate ≥ 10.28% at H20.
  Experiment 1 gives 24.6% [19.2, 31.1].

### Per judge

| | J1 Mistral-Small-3.2 | J2 Claude Haiku 4.5 | J3 Llama-3.3-70B |
|---|---|---|---|
| A1 valid verdicts | 100.0% [99.6, 100.0] (1034/1034) | 99.7% [99.2, 99.9] (1031/1034) | 99.5% [98.9, 99.8] (1029/1034) |
| Final API errors | 0 | 0 | 0 |
| B1 CC, RB2 Focus + Math | 70.2% [61.6, 77.7] (85/121) | 72.9% [64.2, 80.1] (86/118)¹ | 72.7% [64.2, 79.9] (88/121) |
| CC, Focus | 67.6% [56.3, 77.1] (50/74) | 73.0% [61.9, 81.8] (54/74) | 78.4% [67.7, 86.2] (58/74) |
| CC, Math | 74.5% [60.5, 84.7] (35/47) | 72.7% [58.2, 83.7] (32/44)¹ | 63.8% [49.5, 76.0] (30/47) |
| A2 PF, RB2 (direction) | 25.6% [18.7, 34.1] (31/121) (−0.48) | 22.0% [15.5, 30.3] (26/118) (−1.0, always B) | 22.3% [15.8, 30.5] (27/121) (+0.85) |
| A2 PF, E20 (direction) | 4.6% [2.4, 8.5] (9/197) (−0.33) | 8.1% [5.1, 12.8] (16/197) (−1.0, always B) | 11.7% [7.9, 17.0] (23/196) (+1.0, always A) |
| Chooses longer, RB2 (per verdict) | 36.8% [31.0, 43.0] (89/242) | 41.0% [35.0, 47.3] (98/239) | 33.5% [27.8, 39.6] (81/242) |
| Chooses longer, UF H20 | 63.8% [59.0, 68.4] (254/398) | 68.1% [63.4, 72.5] (271/398) | 70.8% [66.1, 75.1] (279/394) |
| Chooses longer, UF E20 | 75.9% [71.4, 79.8] (299/394) | 78.2% [73.8, 82.0] (308/394) | 75.3% [70.8, 79.3] (296/393) |

¹ 3 J2 Math items left out because one verdict was invalid (J2 began reasoning instead of answering).

Invalid outputs: J2's 3 were truncated reasoning ("I need to evaluate both responses…"); J3's 5 were the string
`!!!!!!!!!!!!!!!!` returned with HTTP 200, which looks like a serving fault.

**Reading against the gates** (thresholds from the v1 draft; Tier B uses the 95% CI):

| Gate | Threshold | Status |
|---|---|---|
| A1 validity | ≥ 0.98 | all three pass. The H20/E20 invalid-rate ratio was not computed. `first_attempt_valid` in `panel_metrics.json` counts HTTP rate-limit retries, not content re-asks (none were made), so use `valid_of_ok` |
| A2 position | PF ≤ 0.25 on RB2 and E20 | J2 and J3 pass. J1 is at 25.6% on RB2, one item above the line (30/121 would pass) |
| A3 stability | ≥ 0.95 after ≥ 24 h | not run; the same-day retest is below |
| B1 competence | CC ≥ 0.65 | **undetermined** for all three: point estimates 70–73%, lower bounds 61.6–64.2%. RB2 items carried no judge-family tags, so the own-family exclusion was not applied |
| B2–B5 | | not run (no human near-ties, ties, pointwise arm or agreement statistic) |

Position bias runs in opposite directions for J2 (always slot B) and J3 (slot A). Because a Reversed verdict needs
R in both orders from every judge, pure position-following cannot produce a reversal: it shows up as AO instead.

### Length check on RB2 (computed for this report, not by `analyze_panel.py`)

The RB2 rate of "chooses longer" (33.5–41.0%) **is not evidence against a length preference on its own**. In the
121 RB2 items analysed, the correct answer is the longer one in only 28.9% (35/121), so a judge with no length
preference and ~80% accuracy would also pick the longer response about 37% of the time. The cleaner test is accuracy
conditional on which answer is longer (per verdict, both orders pooled, so the intervals are somewhat too narrow):

| Judge | Accuracy when the correct answer is longer | Accuracy when it is shorter |
|---|---|---|
| J1 | 84.3% [74.0, 91.0] (59/70) | 82.6% [76.2, 87.5] (142/172) |
| J2 | 92.8% [84.1, 96.9] (64/69) | 80.0% [73.4, 85.3] (136/170) |
| J3 | 80.0% [69.2, 87.7] (56/70) | 85.5% [79.4, 90.0] (147/172) |

J1 and J3 show no lean toward longer answers on RB2. J2 is more accurate when the correct answer is longer, a
possible lean toward length. This is exploratory [verified 2026-10-05, recomputed from `raw/panel_raw.jsonl.gz` and
the pinned RB2 file]. The 81.6% length share among reversals still has to be separated from length bias by the
length-matched placebo in Experiment 2.

### Cross-check

**Retest, same prompts, temperature 0** (per verdict, both orders):

| Judge | Same answer as the panel run |
|---|---|
| J1 | 100% [96, 100] (100/100) |
| J2 | 99% [94, 100] (95/96) |
| J3 | 96% [90, 98] (96/100) |

**Other models on the same pairs** (both orders; counts are pairs with a valid verdict in both orders):

| Model | H20 order-consistent | On panel-Reversed pairs: also reverses | On panel-Reversed pairs: keeps the UF label | On panel-Confirmed pairs: agrees |
|---|---|---|---|---|
| Claude Sonnet 5 | 83% [75, 89] (92/111) | 89% [77, 95] (41/46) | 0% [0, 8] (0/46) | 91% [80, 97] (42/46) |
| GPT-4.1 | 77% [69, 84] (88/114) | 82% [69, 91] (37/45) | 2% [0, 12] (1/45) | 91% [79, 96] (40/44) |
| Gemini 3.1 Flash-Lite | 81% [73, 87] (95/117) | 80% [66, 89] (36/45) | 9% [4, 21] (4/45) | 84% [71, 91] (41/49) |
| GLM-4.5-Air | 76% [68, 82] (94/124) | 94% [83, 98] (46/49) | 0% [0, 7] (0/49) | 90% [79, 96] (46/51) |

- Of the 49 panel-Reversed pairs, the number of other models that also reverse them in both orders was 4 models for
  23 pairs, 3 for 18, 2 for 6 and 1 for 2.
- **Reversed by at least 3 of the 4 other models: 84% [71, 91] (41/49).** GPT-4.1, from the labeller's own family,
  reverses 82% of them.
- Of those 41, the UF-rejected (now preferred) response is longer in 80% [66, 90] (33/41).

### Follow-up: what Selective DPO's difficulty score measures (2026-10-12)

Exploratory, $0, no API calls: `code/analyze_loss.py`, full output in `results/loss_vs_panel.md`. Selective DPO calls
a pair difficult when reference models trained on other data give it a high held-out DPO loss against its given
label (Definition 3.1), and reads that as the pair exceeding the model's capacity. The four tests and their readout
rules were fixed before the results were seen; a blind re-implementation reproduced every number, a code review
found no error that changes them, and a skeptic review narrowed the wording (below). Within the H20 non-tie sample
(n = 195):

- **The panel reverses more labels as the loss rises:** 14% [7, 24] → 23% [15, 35] → 38% [28, 51] across Qwen2.5-7B
  loss tertiles (trend p = 0.001), while unanimous confirmations fall, 32% → 31% → 8% (p = 0.001).
- **It is not length, the labeller's score gap, or same-family judges:** odds ratio per SD of loss 1.74 [1.23, 2.46]
  with the length ratio controlled, 1.50 [1.07, 2.10] with the UF score gap controlled, and unchanged without the
  Llama or Mistral judge for those orderings.
- **Same direction for all four released orderings,** strong for Qwen, Gemma and Llama (Holm-adjusted p ≤ 0.011),
  weak for Mistral (not significant after Holm). The orderings are correlated, so these are not independent
  replications.
- **The reversals sit where the labeller's own scores were close:** median UF score gap 1.0 for reversed vs 2.5 for
  confirmed pairs. Across all 60,679 pairs, the share of exact score ties rises from 6% to 26% across loss deciles.
- **Not shown:** that the loss ignores genuine difficulty. The share of pairs on which a judge's two orders disagree
  is flat across loss, but that proxy mostly reflects position bias.
- **Reading:** the top of the loss ranking is enriched for unreliable labels (ties, close scores and panel
  reversals). The loss is barely above chance (median implied probability of the UF-chosen response 0.49 in H20).
  The panel and the reference models are LLMs, so a reversal is not yet a verified label error.

## Spend

| Run | Spent | Cap | Note |
|---|---|---|---|
| Panel | $1.72 | $6.00 total ($5.50 OpenRouter, $0.50 Anthropic) | includes the smoke calls; ledger total equals the sum of raw-log costs |
| Cross-check | $1.98 | $2.00 | plus $0.01 for its 8-call smoke test |
| **Total** | **≈ $3.71** | | all through OpenRouter at list price |

## Deviations and known issues

**Declared in the freeze record** (`results/freeze_record.json`, `deviations`):

1. **J2 route.** J2 (Claude Haiku 4.5) was called synchronously through OpenRouter, pinned to provider `anthropic`
   with fallbacks off, instead of the planned Anthropic Message Batches, because the direct Anthropic API was not
   available at run time (HTTP 400 on the smoke calls). Same model; seed and logprobs not sent for J2; list price
   $1/$5 per M tokens instead of the batch $0.50/$2.50.
2. **Not run:** the pointwise arm, the ≥ 24 h retest (R1), the empty-response and identical-text controls (C-empty,
   C-null), the tie battery, the GLM-4.5-Air alternate judge and the evaluator calibration.
3. **Not run:** the HelpSteer3 human near-tie battery (gate B2).
4. **Not run:** the UF score-tie strata. Only the H20 and E20 non-tie strata were judged.
5. `top_p` and `top_k` were not sent (provider defaults), so `require_parameters` does not filter out the pinned
   endpoints.
6. The protocol was frozen locally (the freeze record, with SHA-256 hashes and a timestamp) before the first
   main-stage call; there is no public registration.
7. Gate thresholds are those of the v1 draft. This is an instrument test, not a confirmatory result.

**Found during and after the run** (adversarial code review of the runner, 2026-10-04, plus checks of the raw logs):

8. **Delimiter filter too strict.** The filter flagged 39 of the 950 drawn items (33 of the 550 main items, 6
   reserve), all because of `{{` or `}}` in LaTeX or code; none contained a template tag. The 33 main items were not
   sent and reserve items did not replace them: RB2 Math 28 of 75 (37%), RB2 Focus 1, H20 1, E20 3. B1 on Math is
   therefore biased toward LaTeX-free problems. The template is filled in one regex pass, so braces in the content
   cannot cause a second substitution. Fix: match only the six tags and the three exact placeholders. The 33 items
   have not been run.
9. **Rate-limit failures and resends.** 50 calls (J3 37, J1 13) still ended HTTP 429 after 4 attempts, and the 20 J2
   smoke calls on the direct Anthropic route ended HTTP 400. All 70 were re-sent after the main stages (only
   successful requests are marked done) and all succeeded. The raw log therefore holds 3,172 records for 3,102 request
   keys; analysis uses the latest record per key. A further 585 calls succeeded after 1–3 in-call retries. During the
   run, the runner's own checkpoint metrics counted the 429s as invalid verdicts (a false A1 failure for J3, and
   deflated Reversed and Confirmed rates). The checkpoints are superseded and not archived.
10. **Gate statistics recomputed.** The runner's checkpoint metrics pooled both orders into one per-verdict accuracy
    and pooled datasets for position flips. `analyze_panel.py` recomputes B1 as CC (both orders correct) and A2
    per dataset with its direction, from the raw log, with no new calls. `results/` holds only these recomputed
    numbers.
11. **Response data not kept.** The panel log keeps one record per request (final attempt only) and drops the
    request and response bodies, the logprobs requested for J1 and J3, `finish_reason` and response ids. These
    cannot be recovered without paying again, and the five `!!!!` outputs from J3 cannot be diagnosed. The
    cross-check log keeps full response bodies.
12. **Ledger edge cases** (low severity; amounts were tiny): non-network errors could escape a call without settling
    its reservation; worker results were never checked, so such errors would be silent; nothing locked against two
    concurrent runs. None occurred: the ledger total equals the raw-log costs.
13. **Protocol details not in the declared list:** J3 judged UF items before the planned Stage-1 J3 decision was
    hash-logged; RB2 Precise IF and Factuality were not sampled; RB2 items had no judge-family tags; `max_price` and
    `transforms: []` were not sent; the runner folded refusals and API errors into INVALID (`analyze_panel.py` keeps
    API errors separate); 40 J1/J3 smoke calls made under the superseded smoke freeze were reused (same request keys,
    which hash the prompt, but their request bodies were not logged).
14. **Cross-check:** 35 of the 1,500 planned calls were not sent because the $2.00 cap was reached (the script skips
    a call whose worst-case cost would exceed the cap): J2 retest 4, Claude Sonnet 5 9, GPT-4.1 15, Gemini 7. Claude
    Sonnet 5 gave 9 invalid outputs and Gemini 2 empty ones. The retest was same-day (see above).

## Freeze record

`results/freeze_record.json` was written at 2026-10-04 21:59:28 PT, before the first main-stage call. It
supersedes `results/freeze_record_superseded_smoke.json` (SHA-256 `f5359688…d721130`), which was written at 21:58:05
for the direct-Anthropic J2 route and abandoned after the smoke calls failed; caps were rebalanced, total unchanged
at $6.00. All hashes are SHA-256; "matches" was checked on 2026-10-05.

| Field | Hash | What it covers |
|---|---|---|
| `template_sha256` | `36192d78036104addd85d836ed5ae39acbab7c76a467d59a4c7e9b847728fabe` | matches `code/prompts/uf4_pairwise_v1.0/user_pairwise.txt` |
| `system_prompt_sha256` | `9ab11ba3323ed24d302dd6880c417805628d2c68a695fdbb937809ea445eb3fa` | matches `code/prompts/uf4_pairwise_v1.0/system.txt` |
| `sample_manifest_sha256` | `dc9c02b0594a40493240754218288dac8adffb0cdba6bffebc524182740ea194` | canonical JSON (sorted keys, no spaces, UTF-8) of the list in `raw/panel_sample_manifest.json.gz`; matches |
| `uf_parquet_sha256` | `0f951ca4502001d31f3e4c70716ae51d20e4ce4f847d12b6a6695a40d4d353a8` | UF-binarized `train_prefs` at `3949bf5f`; matches the file in `data/hf/` |
| `rb2_parquet_sha256` | `c8ec60efbd75d2f9dcba4121e6101f7a6015abc38a34e034ae2c7ae886265958` | RewardBench 2 test at `7ff08853`; matches the file in `data/hf/` |
| `selector_sha256` | `dff256d2eeffb75dffb6ed99e6a66face32fdad4a9a2cd7cd05b7acdafe5ea13` | Selective DPO Qwen2.5-7B learning order; matches `data/gao_qwen-2.5-7b.csv` and the copy under `data/github/glorgao/` |
| `script_sha256` | `1315669cdf6cb2e75fb07ece2e4d0b1c5b28c3b59c452ea1fab14b43a4fc8f3b` | the runner **as run**, archived byte-identical as `run_panel_as_run.py.gz`, kept outside git (`data/as-run/`, available from the team on request) |
| `protocol_v1_sha256` | `423f7746f09922f1883165edf1ab58d06b5c1d189bfbb58cc263dfdcbf34e18e` | the v1 protocol draft in force on 2026-10-04, kept outside git as `data/as-run/protocol_v1_as_frozen.md`. `docs/protocol.md` is the later v1.1 draft and does not match |

The scripts in `code/` were renamed and path-edited after the run (new data paths, a spend guard, archived raw
logs as input), so their hashes no longer match `script_sha256`. Sampling, rendering, request construction and
verdict parsing are unchanged. The request keys in the raw log hash the run ID recorded in the freeze record, which
is why the scripts keep that string.

## Files

| Path | Contents |
|---|---|
| `code/run_panel.py` | the panel runner (path-edited copy; paid stages refuse to start without `--i-understand-this-spends-money`) |
| `code/analyze_panel.py` | recomputes every panel metric from `raw/` and `data/`; no API calls |
| `code/run_crosscheck.py` | the cross-check runner (path-edited copy; same spend guard) |
| `code/analyze_crosscheck.py` | recomputes the cross-check summary; no API calls |
| `code/analyze_loss.py` | the follow-up: Selective DPO's loss vs the panel's verdicts; no API calls |
| `raw/panel_raw.jsonl.gz` | 3,172 records: `request_key`, `judge`, `item_key`, `set`, `stratum`, `order`, `payload_sha256`, `attempts`, `status`, `text`, `parse`, `letter`, `usage`, `cost_usd`, `served_provider`, `served_model`, `stop_reason`, `t`, `error_body` |
| `raw/panel_ledger.jsonl.gz` | spend ledger: 3,172 reservations and 3,172 settlements |
| `raw/panel_sample_manifest.json.gz` | the 950 drawn items (550 main + 400 UF reserve): `item_key`, `set`, `stratum`, `reserve`, `collision` |
| `raw/crosscheck_raw.jsonl.gz` | 1,465 records: `part` (R retest, M other models), `model`, `item_key`, `order`, `status`, `attempts`, `text`, `parse`, `letter`, `cost_usd`, `served_provider`, `served_model`, `panel_category`, `stratum`, `response` (full body) |
| `raw/crosscheck_raw_smoke.jsonl.gz` | the cross-check's 8 smoke calls |
| `results/panel_summary.md`, `results/panel_metrics.json` | panel metrics (output of `analyze_panel.py`) |
| `results/crosscheck_summary.md` | cross-check summary (output of `analyze_crosscheck.py`) |
| `results/loss_vs_panel.md`, `results/loss_vs_panel.json` | the follow-up analysis (output of `analyze_loss.py`) |
| `results/crosscheck_plan.json` | the cross-check's item lists (50 retest keys, 150 model keys) and panel counts |
| `results/freeze_record.json`, `results/freeze_record_superseded_smoke.json` | freeze records (above) |

Item keys: `uf:<prompt_id>` for UF and `rb2:<subset>:<id>` for RB2. No item text is stored in `raw/`; the scripts
rebuild it from the pinned files in `data/`.

## Reproduce

Needs the environment (`uv sync`) and the pinned files in `data/` (`make data`). From the experiment folder:

```bash
make reproduce      # runs the two commands below
nice .venv/bin/python code/analyze_panel.py --check        # panel metrics vs results/
nice .venv/bin/python code/analyze_crosscheck.py --check   # cross-check summary vs results/
```

Checked on 2026-10-06: every provenance check passes, and the recomputed `panel_metrics.json`, `panel_summary.md` and
`crosscheck_summary.md` are byte-identical to the files in `results/`. The as-run script check is reported as `skip`
when `data/as-run/` is absent.

Both scripts read only `raw/*.gz`, `results/` and `data/`, make no API calls and finish in seconds. Without a flag
they print; `--check` compares with the files in `results/` and exits with status 1 on any difference; `--write`
overwrites them. `analyze_panel.py` first runs provenance checks: the as-run script (if present), sample manifest, template and
data hashes must match the freeze record, and re-rendering the requests from `data/` must reproduce every logged
request key and payload hash. `analyze_crosscheck.py` also recomputes the cross-check item plan from the panel log
and requires it to equal `results/crosscheck_plan.json`.

Do not re-run `run_panel.py` or `run_crosscheck.py`. They make paid calls, and a re-run would not reproduce the
archived verdicts exactly (provider-side nondeterminism, model retirements). The OpenRouter key is read from the
environment, never from a file in the repository (see [`docs/providers.md`](docs/providers.md)).
