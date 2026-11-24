# Experiment 1: judge panel

**Question.** Among the UltraFeedback pairs that Selective DPO discards as too hard, how often do independent LLM
judges reverse the label?

**Run.** On 2026-10-04, three judges (Mistral-Small-3.2, Claude Haiku 4.5, Llama-3.3-70B) judged 199 non-tie pairs
from the hardest 20% and 197 from the easiest 20%. They did not see the label, and each pair was shown in both
orders. A pair counts as reversed only when all six verdicts prefer the answer UltraFeedback rejected. The run cost
$3.70: $1.72 for the panel and $1.98 for the cross-check.

**Result.** 49 of 199 hard pairs reversed (24.6%, 95% CI 19.2–31.1%), against 0 of 197 easy pairs (0–1.9%). The full
write-up is in [`report.md`](report.md).

**Reproduce:** `make reproduce`.

| File | What it does |
|---|---|
| `run_panel.py`, `run_crosscheck.py` | Paid runners of the 2026-10-04 run; not re-run |
| `analyze_panel.py` | Recomputes every panel metric from `raw/` and compares it with `results/` |
| `analyze_crosscheck.py` | Recomputes the cross-check summary |
| `analyze_loss.py` | Follow-up: Selective DPO's loss vs the panel's verdicts |
| `prompts/uf4_pairwise_v1.0/` | Experiment 1's judge prompts; the hashes of the system and pairwise prompts are in `results/freeze_record.json` |
| `raw/` | Raw API logs of the run, never edited |
| `results/` | Metrics and summaries that `make reproduce` checks byte for byte |
| `judge_panel.py` | The Audit DPO judge panel |
| `prompts/panel_v2.0/` | Its prompts: `system.txt`, `pairwise_main.txt` and the two rewordings `pairwise_reword_1.txt`, `pairwise_reword_2.txt`; hashes in `audit_dpo/constants.yaml` (`panel_prompts`) |

## Audit DPO judge panel

`judge_panel.py` builds the judge requests for the census and the wording check, sends them, scores the verdicts and
runs the blinded author audit. It has made no paid call yet. The commands, in the order they run:

```bash
nice .venv/bin/python experiment_01_judge_panel/judge_panel.py build --set census --run-id <id>
nice .venv/bin/python experiment_01_judge_panel/judge_panel.py run --run-id <id> --cap <usd> \
    --approval <approval.json> --i-understand-this-spends-money   # paid
nice .venv/bin/python experiment_01_judge_panel/judge_panel.py audit-sheet --census-run-id <id> --run-id <audit id>
# only after all three audit sheets are back
nice .venv/bin/python experiment_01_judge_panel/judge_panel.py score --run-id <id> --unblind
# at least 24 h after the census's last call; then run and score the wording run
nice .venv/bin/python experiment_01_judge_panel/judge_panel.py build --set wording --source-run-id <census id> \
    --run-id <id> --unblind
nice .venv/bin/python experiment_01_judge_panel/judge_panel.py audit-score --run-id <audit id> --labels <dir>
```

[`docs/protocol.md`](../docs/protocol.md) §9 gives what each command does and refuses, the approval file, the outputs
and the cost.
