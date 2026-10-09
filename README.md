# Are Hard Examples Hard or Mislabeled? A Label-Swap Test of Discarded Pairs in Direct Preference Optimization

## Abstract

Preference data is the training signal for aligned LLMs, yet methods that select this data rarely ask whether the
pairs they discard are mislabeled. Data selection methods for Direct Preference Optimization (DPO) often drop the
pairs a model finds hardest to learn, on the view that these pairs are too difficult to help. We examine the
UltraFeedback pairs that Selective DPO discards as too hard. In an initial pilot, a panel of three LLM judges from
different model families, each asked in both presentation orders, unanimously reversed GPT-4's label on 25% of these
pairs (95% CI 19–31%), compared with 0% of the easiest pairs. Four further models, including GPT-4.1, confirmed most
of these reversals (84%), and verdicts were stable on re-asking. Most reversals favored the longer response (82%),
although the same judges did not prefer longer answers on benchmark pairs with known answers. We then hold the hard
pairs fixed and change only their labels, flipping the pairs the panel reverses, and compare this with flipping the
same number of pairs at random or by response length. [Training small Qwen3 models with DPO on each version, we
expect correcting these labels to close most of the gap in length-controlled win rate between models trained on hard
and on easy pairs, while random flips do not.] If so, much of the reported harm of hard pairs comes from label errors
rather than difficulty, and we should check hard pairs before discarding them.

## Getting started

Requires [uv](https://docs.astral.sh/uv/).

```bash
cd experiment-1-judge-panel
uv sync
make data        # download the pinned public datasets
make reproduce   # recompute the Experiment 1 results from the archived logs (no API calls)
```

Results: [`experiment-1-judge-panel/report.md`](experiment-1-judge-panel/report.md).
