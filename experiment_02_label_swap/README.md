# Experiment 2: label-swap training

**Status:** planned. No code yet.

**Question.** Does flipping the labels the judge panel reverses, instead of discarding those pairs, train better DPO
models than keeping or discarding them? Is the effect larger than flipping the same number of labels at random or by
length?

The runs, controls, metrics and statistics are in [`docs/plan.md`](../docs/plan.md) §4–7. Training runs on a cloud
GPU host, never on a laptop. Install the training packages there only, with `uv sync --group train`; the group is not
defined yet. Follow [`docs/code-guidelines.md`](../docs/code-guidelines.md).
