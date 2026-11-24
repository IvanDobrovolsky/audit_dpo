# Experiment 2: label-swap training

Planned; no code yet. It answers Q2, whether fixing the mislabeled pairs gives a better model than dropping them
(Selective DPO) or keeping them (DPO), and the gain half of Q3. The six arms and their evaluation are Step 7 of
[`docs/plan.md`](../docs/plan.md).

- Audit DPO's flip list is `experiment_01_judge_panel/results/flips.csv`.
- The Easy-50, Rand-50, Len-50 and Easy-Len-50 subsets come from Experiment 3 (`experiment_03_length_vs_hardness/`).
- Training runs on a cloud GPU host. The training packages go in a uv dependency group `train`, installed only there
  with `uv sync --group train`. The group is not defined yet.
