# Experiment 3: length vs hardness

**Question (Q3).** How much of the ranking, and of the gain, comes from response length?

Selective DPO orders pairs from easy to hard and trains on the easier half. This experiment checks how much that
ordering follows response length. It also builds the training subsets that Experiment 2 uses to test how much of the
gain comes from length.

Selective DPO released four orderings, from Qwen2.5-7B, Gemma, Llama and Mistral. We compare length with all four,
and the subsets use the Qwen2.5-7B one. Lengths are counted in characters, and a pair's length is both answers
together.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "nodeSpacing": 30, "rankSpacing": 28}}}%%
flowchart TD
    data[("ultrafeedback_binarized + openbmb/UltraFeedback<br/>selective-dpo-difficulty-scores (4 models) + nvidia/HelpSteer3")] --> lengths["length_vs_hardness.py<br/>Length vs 4 orderings, GPT-4 score gap and HelpSteer3"]
    data --> subsets["build_subsets.py<br/>Pick Easy-50, Rand-50, Len-50, Easy-Len-50 (30,340 each)"]
    lengths --> results[("results/<br/>length_vs_hardness.json, length_subsets.json")]
    subsets --> results
    subsets --> publish["publish_subsets.py<br/>Upload training table to Hugging Face"]
    publish --> hf[("auditdpo/length-subsets<br/>length_subsets.csv")]
    hf --> exp2["Experiment 2 (length-control methods)"]

    classDef step fill:#F4F1EB,stroke:#8C1515,color:#2E2D29
    class data,lengths,subsets,results,publish,hf,exp2 step
    linkStyle default stroke:#B1040E
```

## Run

Measure length against difficulty:

```bash
make experiment3:length_vs_hardness
```

Build the training table and check it against the published one:

```bash
make experiment3:build_subsets
```

Publish the training table to Hugging Face:

```bash
make experiment3:publish_subsets
```

Recompute and check the results and the training table:

```bash
make experiment3:reproduce
```

Every random subset is a hash rank on the public `SEED` in [`audit_dpo/config.py`](../audit_dpo/config.py).

## Published datasets

Experiment 3 publishes the training table on Hugging Face at
[auditdpo/length-subsets](https://huggingface.co/datasets/auditdpo/length-subsets). Experiment 2 trains on it:
[`length_subsets.csv`](https://huggingface.co/datasets/auditdpo/length-subsets/blob/552b529b59fc72c6bae9fc668c860fc1fe0ef713/length_subsets.csv), one row
per pair (60,679), sorted by `prompt_id`, with a 0/1 column per subset of 30,340 pairs.

| Column | Subset |
|---|---|
| `in_easy50` | Easy-50: Selective DPO's kept half |
| `in_rand50` | Rand-50: a random half |
| `in_len50` | Len-50: a random half that matches Easy-50 on length group, which answer is longer, and chat or task |
| `in_easylen50` | Easy-Len-50: the easiest half of each of 10 length groups |

## Results

| File | Holds |
|---|---|
| [`results/length_vs_hardness.json`](results/length_vs_hardness.json) | for each of the four orderings, length in each difficulty bin, difficulty in each length decile, and Spearman correlations. Also the median length and how often the longer answer wins, by GPT-4's score gap and by HelpSteer3's preference strength |
| [`results/length_subsets.json`](results/length_subsets.json) | the rules' settings and checks, and per subset its size, overlaps, length groups, length against Easy-50 (KS test), and task and tie shares |

Task prompts are the ones from FLAN and FalseQA, and every other prompt counts as chat. A tie is a pair where GPT-4
gave both answers the same score.

## Files

<details open>
<summary>Files</summary>

- [`config.py`](config.py): the results folder and the training subsets' rules
- [`length_vs_hardness.py`](length_vs_hardness.py): length against difficulty
- [`subsets.py`](subsets.py): pick the four training subsets
- [`build_subsets.py`](build_subsets.py): build and check the training table
- [`publish_subsets.py`](publish_subsets.py): publish the training table
- [`reproduce.py`](reproduce.py): recompute and compare the results and the table
- [`results/`](results/): the results files

</details>

## Open questions for the team

Default in brackets.
1. Len-50 cells: settled, all three (length group × longer answer × chat/task).
2. One draw for all three seeds, or a new draw per seed? [one]
3. Training order: shuffled or easy-to-hard? [same for every run]
4. Pairs over 1,024 tokens: truncate or drop? [truncate]
5. Does full DPO use the same 60,679 pairs? [yes]
6. Which file format does training need? [open]
