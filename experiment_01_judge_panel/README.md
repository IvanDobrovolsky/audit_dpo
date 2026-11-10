# Experiment 1: judge panel

**Question.** Among the UltraFeedback pairs that Selective DPO discards as too hard, how often do independent LLM
judges reverse the label?

**Run.** On 2026-10-04, three judges (Mistral-Small-3.2, Claude Haiku 4.5, Llama-3.3-70B) judged 199 non-tie pairs
from the hardest 20% and 197 from the easiest 20%. They did not see the label, and each pair was shown in both
orders. A pair counts as reversed only when all six verdicts prefer the answer UltraFeedback rejected. The run cost
$3.70: $1.72 for the panel and $1.98 for the cross-check.

**Result.** 49 of 199 hard pairs reversed (24.6%, 95% CI 19.2–31.1%), against 0 of 197 easy pairs (0–1.9%). The full
write-up, with definitions, deviations and the freeze record, is in [`report.md`](report.md).

**Reproduce** (from the repo root, no API calls, about 10 s):

```bash
make reproduce
```

| File | What it does |
|---|---|
| `run_panel.py`, `run_crosscheck.py` | The paid runners. Do not re-run: a re-run would not reproduce the archived calls |
| `analyze_panel.py` | Recomputes every panel metric from `raw/` and compares it with `results/` |
| `analyze_crosscheck.py` | Recomputes the cross-check summary |
| `analyze_loss.py` | Follow-up: Selective DPO's loss vs the panel's verdicts |
| `prepare_dryrun.py`, `prepare_ledger.py`, `prepare_count_tokens.py` | Offline preparation for the registered judge-panel calibration |
| `calibrate_panel.py` | Stage 1 of the judge-panel calibration (panel v2): build, run (paid), score; see below |
| `prompts/uf4_pairwise_v1.0/` | The frozen judge prompts; their SHA-256 hashes are in `../dpoaudit/constants.yaml` |
| `raw/` | Archived raw API logs (tracked; never edited) |
| `results/` | Metrics and summaries that `make reproduce` checks byte for byte |

## Stage 1 calibration (panel v2)

Status: code written and dry-run built on 2026-11-10; **no paid call has been made**. Pins, sizes and caps are in
`../dpoaudit/constants.yaml` (`panel_v2_judges`, `stage1`) and await the team's approval. Protocol:
`../docs/protocol.md` §1, §2.4, §2.5, §3.1, §5.

| Step | What runs | Requests | Estimate (point / worst case) | Cap |
|---|---|---|---|---|
| 1a | `pairwise_main` on all four candidates (Claude Haiku 5.5, Gemini 3.1 Flash-Lite, Llama 3.3 70B, Llama 4 Scout): RB2 200, HS3-slight 150, TIE 100, both orders; padding probe on 50 RB2 Focus/Math pairs (filler on the worse response, and on the better one as a control) | 4,400 | $2.04 / $7.10 | $5 |
| 1b | `reword_1`, `reword_2`, `rubric` on 150 battery pairs (hash draw), Claude, Gemini and the chosen Llama, both orders; `pairwise_main` is reused from 1a | 2,700 | $1.70 / $6.01 with Llama 3.3; $1.02 / $2.77 with Scout | $3 |
| Retest | 1a's plain main-prompt requests again, replicate 2, at least 24 h after 1a | 3,600 (all four) | $1.64 / $5.70 | to set |

Estimates come from `build` [estimated, not measured]: Llama 3.3 prompt tokens from the local Llama-3.1 proxy
tokenizer, other models bytes / 3.5 [assumed]; the Gemini point estimate assumes all 256 output tokens are used,
because its thought tokens are unknown before the smoke test. Worst case = one token per byte plus the full
max_tokens. The ledger reserves the worst case per call and releases it when the call settles, so a run stops only
if spent + reserved would pass the cap. The 5.5% OpenRouter fee is included.

```bash
# $0, no network: items, requests, manifest and the cost estimate in runs/<run_id>/
nice .venv/bin/python experiment_01_judge_panel/calibrate_panel.py build --stage 1a --run-id <id>
nice .venv/bin/python experiment_01_judge_panel/calibrate_panel.py build --stage 1b --llama llama33 --run-id <id>
nice .venv/bin/python experiment_01_judge_panel/calibrate_panel.py build --stage retest --source-run-id <1a id> --run-id <id>

# PAID, after the team's go-ahead; refuses on a dirty tree, a changed manifest, a cap above the stage cap,
# or a missing or expired approval file
nice .venv/bin/python experiment_01_judge_panel/calibrate_panel.py run --run-id <id> --cap 5.00 \
    --approval <approval.json> --i-understand-this-spends-money

# $0: metrics, gates and decision rules from the raw logs
nice .venv/bin/python experiment_01_judge_panel/calibrate_panel.py score --run-id <1a id> --run-id <1b id> --run-id <retest id>
```

The approval file is JSON: `{"stage", "run_id", "cap_usd", "requests_sha256", "approved_by", "expires_utc"}`, with
`requests_sha256` from `runs/<run_id>/manifest.json` and an expiry at most 24 h ahead. Create `runs/KILL` to stop a run.

**Outputs.** `runs/<run_id>/`: `items.jsonl`, `requests.jsonl`, `manifest.json` (git commit and dirty flag, prompt,
constants and code hashes, pins, counts, estimate, overlap with Experiment 1), `raw.jsonl` (one line per attempt:
request and response bodies with hashes, provider and model returned, usage, timestamps, parsed verdict; no
headers except an allow-list), `ledger.jsonl`, `run_summary.json`. `score` writes `results/stage1_summary.md` and
`results/stage1_summary.json`: per judge and prompt, accuracy (RB2 correct answer, HS3 human-preferred; both-order
average), order consistency, slot-following (PF), length lean, padding switch rate, wording change rate, retest
agreement and invalid-answer rate, with gates A1–A3 and B1–B3 and the Llama choice suggested by the protocol §3.1
rule.

**Prompt decision rule** (fixed before any Stage 1 verdict): the main prompt (`pairwise_main`) stays unless a
rewording is clearly more accurate, meaning the lower end of its accuracy interval (item bootstrap, pooled over the
three judges on the 150 Stage 1b pairs) is above the main prompt's point estimate, and it is no less
order-consistent. Any switch is reported as a deviation from the plan.

**Overlap with Experiment 1.** The calibration uses the current seed, and the RB2 hash purposes match Experiment 1's,
so all 150 RB2 Focus and Math items of Stage 1a are Experiment 1's RB2 items (150 of 450 battery items; 63 of the 150
Stage 1b pairs) [verified, `build` output]. How they count is open (protocol §10 item 17).
