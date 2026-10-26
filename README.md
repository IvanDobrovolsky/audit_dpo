# Are Hard Examples Hard or Mislabeled? A Label-Swap Test of Discarded Pairs in Direct Preference Optimization

## Abstract

Preference data are costly to collect, yet data selection methods for Direct Preference Optimization (DPO) often
discard a substantial proportion of available pairs. Selective DPO removes the hardest half of UltraFeedback as too
difficult for the model to learn, and reports gains of 9–16 percentage points in AlpacaEval 2 win rate over standard
DPO. Its difficulty measure, however, captures disagreement with the assigned preference label: pairs are considered
hard when models trained on the remaining data prefer the response labeled inferior. This measure does not
distinguish learning difficulty from labeling error. Moreover, its principal label-noise analysis reverses all labels
in the hardest subset, rather than identifying individual errors. We investigate whether these data can instead be
repaired. In Experiment 1, three LLM judges from different model families evaluated pairs without viewing the
original labels, with each pair judged in both response orders. The judges unanimously reversed GPT-4's preference on
25% of sampled non-tie pairs in the hardest quintile (95% CI, 19–31%), compared with none in the easiest quintile (95%
CI, 0–2%). Among hard pairs, reversal frequency increased with difficulty after adjustment for response length. The
discarded half contained distinct groups: exact score ties, pairs with little model preference, and pairs for which
models strongly preferred the response labeled inferior. Of 49 unanimous reversals, 48 occurred in the last group.
Response length also shapes the difficulty score itself: long pairs fall at both ends of the ranking, and short pairs
fill the discarded middle. In Experiment 2, we will compare DPO training with hard pairs retained, discarded, or
selectively relabeled, at a judging cost of less than one cent per pair. Controls will include equal numbers of random
and length-matched label reversals, and we will also test softer preference labels for ties and near-ties. To test
whether Selective DPO's gains depend on length, we will compare it with discarding an equal, length-matched random half
and with a length-corrected difficulty ranking. If targeted relabeling outperforms both controls and matches or exceeds
discarding, labeling errors account for part of the apparent harm of hard pairs, and these data should be repaired
rather than discarded; if a length-matched random half matches Selective DPO, part of its benefit comes from response
length rather than difficulty.

## Getting started

Requires [uv](https://docs.astral.sh/uv/).

```bash
cd experiment-1-judge-panel
uv sync
make data        # download the pinned public datasets
make reproduce   # recompute the Experiment 1 results from the archived logs (no API calls)
```

Results: [`experiment-1-judge-panel/report.md`](experiment-1-judge-panel/report.md).
