# Experiment 3: length vs hardness

**Question (Q3)** How much of the ranking, and of the gain, comes from response length?

This experiment measures the ranking half and builds the training subsets with which Experiment 2 measures the gain
half. The rules are Step 5 of [`docs/plan.md`](../docs/plan.md).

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

## Length against difficulty

`length_vs_hardness.py` compares length with three measures of difficulty, all from released files. The measures are
Selective DPO's held-out loss for each of its four released orderings, GPT-4's score gap in UltraFeedback, and
annotators' preference strength in HelpSteer3. The split into task prompts (FLAN, FalseQA) and chat prompts comes from
the six raw UltraFeedback files that `make data` downloads.

**Findings** (`results/length_vs_hardness.json`):
- Longer pairs tend to have more extreme difficulty scores, very easy or very hard (Spearman 0.34–0.54 across the four
  orderings).
- Length is U-shaped against difficulty. Under the Qwen2.5-7B ordering, the median length of both answers together is
  4,531 characters in the easiest 5%, 578 around the 65th percentile and 3,960 in the hardest 5%. The shortest
  pairs, at the bottom of the U, are in the half Selective DPO drops.

## Training subsets

`build_subsets.py` builds four training subsets, 30,340 pairs each (rules in `subsets.py`, settings in `config.py`):
- **Easy-50:** Selective DPO's kept half.
- **Rand-50:** a random half.
- **Len-50:** a random half with Easy-50's length mix.
- **Easy-Len-50:** the easiest half of each of 10 length groups.

Experiment 2 trains on them: Easy-50 is the Selective DPO run, and the other three are compared with it.

The training table has one row per pair, sorted by prompt_id, with a 0/1 column per subset. It lives on Hugging Face
at [auditdpo/length-subsets](https://huggingface.co/datasets/auditdpo/length-subsets), pinned by revision as
`INPUTS["length_subsets"]` in `audit_dpo/config.py`, and `make data` downloads it.
- `build_subsets.py` builds the table, stops if it differs from the published table in any byte, and writes its
  summary, `results/length_subsets.json`.
- `publish_subsets.py` builds the table, uploads it with its dataset card (token from `/etc/secrets/hf`), and prints
  the commit id to set as the `revision` of `INPUTS["length_subsets"]` in `audit_dpo/config.py`.

## Results

| File | Made by | Holds |
|---|---|---|
| [`results/length_vs_hardness.json`](results/length_vs_hardness.json) | [`length_vs_hardness.py`](length_vs_hardness.py) | for each of the four orderings, length by difficulty and by length decile with Spearman correlations; length against GPT-4's score gap, also for task and chat prompts; against HelpSteer3's preference strength |
| [`results/length_subsets.json`](results/length_subsets.json) | [`build_subsets.py`](build_subsets.py) | the rules' settings and checks, and per subset its size, overlaps, length groups, length against Easy-50 (KS test), and task and tie shares |
| [auditdpo/length-subsets](https://huggingface.co/datasets/auditdpo/length-subsets) | [`publish_subsets.py`](publish_subsets.py) | the training table Experiment 2 reads |

## Reproduce

`make reproduce` runs `reproduce.py`. It recomputes both files in `results/` and the training table in memory,
compares them byte for byte with the files on disk and the published table, and exits 1 unless all match. It writes
nothing and needs no token.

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
1. Len-50 cells: length group × longer answer × chat/task, or length group only? [all three]
2. One draw for all three seeds, or a new draw per seed? [one]
3. Training order: shuffled or easy-to-hard? [same for every run]
4. Pairs over 1,024 tokens: truncate or drop? [truncate]
5. Does full DPO use the same 60,679 pairs? [yes]
6. Which file format does training need? [open]
