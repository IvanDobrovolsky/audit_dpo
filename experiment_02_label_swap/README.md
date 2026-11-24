# Experiment 2: label-swap training

**Status:** planned. No code yet.

**Question** (pre-analysis plan, Q2). Does fixing the mislabeled pairs give a better model than dropping them
(Selective DPO) or keeping them (DPO)?

The PAP's six arms, trained on Qwen3 0.6B and 1.7B with 3 seeds each:

| # | Arm | Training data |
|---|---|---|
| 1 | DPO (control) | all pairs, UF labels |
| 2 | Selective DPO (control) | the easier half |
| 3 | Audit DPO (ours) | all pairs, with the judge panel's flip list (`experiment_01_judge_panel/judge_panel.py score`) applied |
| 4 | Rand-50 (control) | a random half |
| 5 | Len-50 (ours) | a length-matched random half |
| 6 | Easy-Len-50 (ours) | the easiest half of each length decile |

Arms 4 to 6 are built in Experiment 3 (`experiment_03_length_vs_hardness/`). Training, evaluation and metrics are in
[`docs/plan.md`](../docs/plan.md) §5–§6, and the open questions (decision rules, SFT checkpoints, score ties on the
flip list) in §8. Training runs on a cloud GPU host, never on a laptop. Install the training packages there only,
with `uv sync --group train`; the group is not defined yet. Follow [`docs/code-guidelines.md`](../docs/code-guidelines.md).
