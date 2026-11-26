# Experiment 2: label-swap training

**Question (Q2).** Does fixing the mislabeled pairs give a better model than dropping them (Selective DPO) or
keeping them (DPO)?.

## Run

TODO: one `make experiment2:<script>` per step, on the GPU host.

## Training sets

| Set | Pairs | Labels | Comes from |
|---|---|---|---|
| DPO | all 60,679 | UltraFeedback's | `audit_dpo.ultrafeedback.load_ranked_pairs()` |
| Selective DPO | Easy-50 (30,340) | UltraFeedback's | `in_easy50` in [auditdpo/length-subsets](https://huggingface.co/datasets/auditdpo/length-subsets) |
| Audit DPO | all 60,679 | the pairs in `flips.csv` swapped | `experiment_01_judge_panel/results/flips.csv` |
| Rand-50 | 30,340 | UltraFeedback's | `in_rand50` |
| Len-50 | 30,340 | UltraFeedback's | `in_len50` |
| Easy-Len-50 | 30,340 | UltraFeedback's | `in_easylen50` |

TODO:

## Published data

TODO:

## Results

| File | Holds |
|---|---|
| TODO | TODO |

**Findings:** TODO.

## Reproduce

TODO: 

## Files

TODO: 
