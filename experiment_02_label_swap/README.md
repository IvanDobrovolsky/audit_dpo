# Experiment 2: label-swap training

**Question (Q2, and the gain half of Q3).** Does fixing the mislabeled pairs give a better model than dropping them
(Selective DPO) or keeping them (DPO)? How much of Selective DPO's gain comes from response length? Planned; the rules
are Step 7 of [`docs/plan.md`](../docs/plan.md).

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 30, "rankSpacing": 28}}}%%
flowchart TD
    data[("Pinned datasets on Hugging Face")] --> sets["Build the six training sets, with Experiment 1's flips.csv"]
    sets --> train["Train: 6 sets × 2 sizes × 3 seeds"]
    train --> evaluate["Evaluate: AlpacaEval 2.0, Arena-Hard-Auto, MT-Bench"]
    evaluate --> published[("Published: checkpoints and evaluations")]
    evaluate --> results[("results/")]

    classDef step fill:#F4F1EB,stroke:#8C1515,color:#2E2D29
    classDef paid fill:#F4F1EB,stroke:#E04E39,stroke-width:3px,color:#2E2D29
    class data,sets,published,results step
    class train,evaluate paid
    linkStyle default stroke:#B1040E
```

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

TODO: the SFT checkpoints (plan, open question 7).

## Published data

TODO: the checkpoints and evaluations on huggingface.co/auditdpo.

## Results

| File | Holds |
|---|---|
| TODO | raw and length-controlled win rates, response length, MT-Bench turn scores, per set, size and seed |

**Findings:** TODO.

## Reproduce

TODO: the seeds and deterministic settings, and what `make reproduce` checks without a GPU.

## Files

TODO: the training and evaluation scripts.
