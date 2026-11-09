# Experiment 3: length vs hardness

**Question.** How much of Selective DPO's difficulty ranking, and of its gain, comes from response length?

**Current part (free).** `length_vs_hardness.py` counts length against three notions of difficulty, all from released
files with no training and no API calls:
- Selective DPO's held-out loss for each of its four released orderings;
- GPT-4's score gap in UltraFeedback;
- annotators' preference strength in HelpSteer3.

```bash
make length   # from the repo root, about 10 s; writes results/length_vs_hardness.json
```

The split into task prompts (FLAN, FalseQA) and chat prompts comes from the six raw UltraFeedback files, which
`make data` downloads. If any of them is missing, the script stops with an error (`dpoaudit/uf_source.py`).

**Findings so far** (from `results/length_vs_hardness.json`):
- The size of the difficulty score grows with total pair length: Spearman 0.34–0.54 across the four orderings.
- Length against difficulty is U-shaped. Under the Qwen2.5-7B ordering, the median combined length of both answers is:
  - 4,531 characters in the easiest 5%;
  - 578 characters around the 65th percentile;
  - 3,960 characters in the hardest 5%.

  The discarded middle is short.

**Planned part (training).** Three runs compare Selective DPO's kept half with a random half, a length-matched random
half and a length-corrected ranking (`docs/plan.md` §3.5, length runs).
