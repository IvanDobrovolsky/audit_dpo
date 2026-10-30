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
| `prompts/uf4_pairwise_v1.0/` | The frozen judge prompts; their SHA-256 hashes are in `../dpoaudit/constants.yaml` |
| `raw/` | Archived raw API logs (tracked; never edited) |
| `results/` | Metrics and summaries that `make reproduce` checks byte for byte |
