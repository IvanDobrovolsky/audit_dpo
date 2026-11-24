# Experiment 2: label-swap training

**Status:** planned. No code yet.

**Question** (pre-analysis plan, Q2). Does fixing the mislabeled pairs give a better model than dropping them
(Selective DPO) or keeping them (DPO)?

The six training runs and their evaluation are in [`docs/plan.md`](../docs/plan.md) §5–§6.
- Audit DPO's flip list is `experiment_01_judge_panel/results/flips.csv`, written by `score_census.py`.
- The Rand-50, Len-50 and Easy-Len-50 subsets (runs 4 to 6 in the plan's table) are built in Experiment 3
  (`experiment_03_length_vs_hardness/`).
- Training runs on a cloud GPU host. The training packages go in a uv dependency group `train`, installed only there
  with `uv sync --group train`. The group is not defined yet.
