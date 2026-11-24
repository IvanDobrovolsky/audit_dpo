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
| `prompts/uf4_pairwise_v1.0/` | Experiment 1's frozen judge prompts; the hashes of the system and pairwise prompts are in `results/freeze_record.json` |
| `raw/` | Archived raw API logs (tracked; never edited) |
| `results/` | Metrics and summaries that `make reproduce` checks byte for byte |
| `judge_panel.py` | The Audit DPO judge panel (PAP §3.3): `build`, `run` (paid), `audit-sheet`, `score`, `audit-score`; see below |
| `prompts/panel_v2.0/` | Its frozen prompts (2026-11-09): `system.txt`, `pairwise_main.txt` and the two rewordings `pairwise_reword_1.txt`, `pairwise_reword_2.txt`; hashes in `../audit_dpo/constants.yaml` (`panel_prompts`) |

## Audit DPO judge panel

`judge_panel.py` runs the judge panel the pre-analysis plan describes (PAP §3.3), with the TA's advice on the prompt
as the 2026-11-22 prompt review applied it. The rules are in [`../docs/protocol.md`](../docs/protocol.md): data §2,
judges §3, prompt §4, flip rule, Q1 and splits §5, agreement §6, wording check §7, author audit §8, running §9.
Judges, prompts and counts are in `../audit_dpo/constants.yaml` (`judges`, `panel_prompts`, `judge_panel`). No paid
call has been made with it.

```bash
# $0, offline: items, requests and manifest in runs/<id>/ (reads the pinned raw UltraFeedback files for the splits)
nice .venv/bin/python experiment_01_judge_panel/judge_panel.py build --set census --run-id <id>

# PAID, after the team's go-ahead
nice .venv/bin/python experiment_01_judge_panel/judge_panel.py run --run-id <id> --cap <usd> \
    --approval <approval.json> --i-understand-this-spends-money

# $0: blinded sheets for the author audit; run it before anyone looks at results
nice .venv/bin/python experiment_01_judge_panel/judge_panel.py audit-sheet --census-run-id <id> --run-id <audit id>

# $0, once all three sheets are back: Q1, agreement, length baseline, splits and the flip list, into runs/<id>/score/
nice .venv/bin/python experiment_01_judge_panel/judge_panel.py score --run-id <id> --unblind

# Wording check, at least 24 h after the census run: build ($0), then run (paid) and score ($0) as above
nice .venv/bin/python experiment_01_judge_panel/judge_panel.py build --set wording --source-run-id <census id> \
    --run-id <id> --unblind

# $0: agreement among the authors and with the panel, once all three sheets are filled in
nice .venv/bin/python experiment_01_judge_panel/judge_panel.py audit-score --run-id <audit id> --labels <dir>
```

| Command | What it does |
|---|---|
| `build --set census` | Judges H50 (the half Selective DPO drops) and E20 (the easiest 20%): 42,474 pairs × 3 judges × 2 orders = 254,844 requests with `pairwise_main`. Writes `items.csv`, `requests.jsonl`, `manifest.json` (git commit, dirty flag and any code file not committed as it is; prompt, constants and code hashes; pins; counts; the cost estimate, point and worst case) and `approval_template.json` |
| `build --set wording` | Up to 1,000 H50 census pairs the flip rule acts on, drawn by hash per census class (500 Reversed, 250 Confirmed, 250 Contested; a smaller class is taken whole), with `reword_1`, `reword_2` and `pairwise_main` again: up to 18,000 requests. Needs `--unblind`; refuses if the census is incomplete or its last call is less than 24 hours old |
| `run` | Sends the requests. Refuses on a cap that is not a finite number above 0, a code file that is untracked or differs from the commit, a manifest that no longer matches, a cap above the approved cap, a missing or expired approval file, or another paid run in progress. The ledger reserves the worst case per call and stops before the cap and at the approval's expiry. A resumed run skips requests with a final answer; final records coded HALT or API_ERROR are sent again |
| `score` | Census (needs `--unblind`): a per-pair table; the Q1 table (Reversed, Confirmed, Contested, Missing, and Contested or Missing, over all pairs, non-tie pairs and ties, in H50 and E20, with Wilson CIs and Missing bounds; H50 − E20 with a Newcombe CI); judge agreement (order consistency, pairwise agreement, Fleiss' κ, Krippendorff's α, Gwet's AC1); the length baseline; invalid answers per judge; the report-only splits (`splits.csv`); `flips.csv`, the prompt_ids of H50 Reversed pairs (the Audit DPO flip list; ties follow `judge_panel.flip_ties`), written only for a complete census (else `flips_INCOMPLETE.csv`); and `reversed_ties.csv`. Wording run: per class, the share that keeps its census class under each wording and under the `pairwise_main` rerun, the paired difference with its CI and McNemar p, and AC1 and α. `--check` recomputes and compares with the saved `score/`. Writes to `runs/<id>/score/` |
| `audit-sheet` | Draws the 100 audit pairs by hash and writes one blinded CSV per author (opaque id, prompt, response A, response B, empty label column; the judges' question with a forced A or B; a per-author A/B order), `INSTRUCTIONS.txt` (the judges' system message, task and rules verbatim) and a separate `key/` folder (the key and the secret salt of the ids and orders). Writes and prints no census result |
| `audit-score` | Fleiss' κ, Krippendorff's α and Gwet's AC1 with bootstrap intervals, among the authors, the authors and the three judges, and the authors and the six judge × order runs; Cohen's κ of the author majority with each judge; the TA's precision (share of flip-list audit pairs where the authors prefer UF-rejected) next to the "pick the longer" rule; agreement with the panel per sample part; the authors' wrong-label share on the random H50 part. Refuses blank labels unless `--allow-blank` |

**Approval file.** A paid `run` needs a JSON file from the team that names the run, the approved cap, the requests
hash from `runs/<id>/manifest.json`, who approved it and when it expires. Create `runs/KILL` to stop a run.

**Outputs.** Everything goes to the git-ignored `runs/<id>/`: `items.csv`, `requests.jsonl`, `manifest.json` and
`approval_template.json` from `build`; then `raw.jsonl` (one line per attempt: the response body, the SHA-256 of the
request body, which is rebuilt from the pinned data and checked against `requests.jsonl`, allow-listed response
headers only, provider and model returned, usage, timestamps and the parsed verdict), `ledger.jsonl`,
`sessions.jsonl` and `run_summary.json` from `run`; and `score/` from `score`. An audit folder holds `sheets/`,
`INSTRUCTIONS.txt`, `key/`, `manifest.json` and, after `audit-score`, `score/`. API keys are read at run time and
never printed, logged or written to files.

**Cost.** The PAP budgets about $80 for the judges (§3.5.2). `build` estimates the census at $51.28 [estimated]; set
its cap at or below the PAP budget. The wording check comes to about $3.2 [estimated], and the prompt review suggests a
$6 cap. Top up OpenRouter before the census (`../docs/protocol.md` §9).

**Note on `report.md`.** Experiment 1's report is a finished record and is not edited. Its references to a
"registered judge-panel calibration" and to "the later v1.1 draft" of `docs/protocol.md` point to an earlier draft
that was removed on 2026-11-23; the current protocol has no calibration step.
