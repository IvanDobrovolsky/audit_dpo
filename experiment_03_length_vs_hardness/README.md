# Experiment 3: length vs hardness

**Question.** How much of Selective DPO's difficulty ranking, and of its gain, comes from response length?

## Length against difficulty

`length_vs_hardness.py` counts length against three notions of difficulty, all from released files:
- Selective DPO's held-out loss for each of its four released orderings;
- GPT-4's score gap in UltraFeedback;
- annotators' preference strength in HelpSteer3.

The split into task prompts (FLAN, FalseQA) and chat prompts comes from the six raw UltraFeedback files that
`make data` downloads.

**Findings** (`results/length_vs_hardness.json`):
- The size of the difficulty score grows with total pair length: Spearman 0.34–0.54 across the four orderings.
- Length against difficulty is U-shaped. Under the Qwen2.5-7B ordering, the median combined length of both answers is:
  - 4,531 characters in the easiest 5%;
  - 578 characters around the 65th percentile;
  - 3,960 characters in the hardest 5%.

  The discarded middle is short.

## Training subsets

`build_subsets.py` builds four training subsets, 30,340 pairs each (rules in `subsets.py`, settings in `config.yaml`
under `length_subsets`):
- **Easy-50:** Selective DPO's kept half.
- **Rand-50:** a random half.
- **Len-50:** a random half with Easy-50's length mix.
- **Easy-Len-50:** the easiest half of each of 10 length groups.

Experiment 2 trains on them: Easy-50 is the Selective DPO run, and the other three are compared with it. To write the
training table, `runs/length-subsets-v1/length_subsets.csv`, and its summary,
`results/length_subsets.json` (an existing run folder is kept when its table is the same, and the script refuses when
it differs):

```bash
nice .venv/bin/python -B experiment_03_length_vs_hardness/build_subsets.py
```

The table has one row per pair, sorted by prompt_id, with a 0/1 column per subset.

## Reproduce

`make reproduce` reruns both scripts and fails if a file in `results/` differs from git.

## Open questions for the team

Default in brackets.
1. Len-50 cells: length group × longer answer × chat/task, or length group only? [all three]
2. One draw for all three seeds, or a new draw per seed? [one]
3. Training order: shuffled or easy-to-hard? [same for every run]
4. Pairs over 1,024 tokens: truncate or drop? [truncate]
5. Does full DPO use the same 60,679 pairs? [yes]
6. Which file format does training need? [open]
