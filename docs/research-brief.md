# Research brief

One page: what we test, what we already know, and what to be careful about. These are notes; the authors write the
paper. The full earlier brief (Experiment 1 details, Selective DPO's ICML reviews, the labelling-procedure and
pluralism analyses, theory notes, course connections) is archived in the git-ignored
`runs/archive-docs-2026-11-22/research-brief.md`. Plan: `docs/plan.md`. Judge rules: `docs/protocol.md`. References:
`docs/related-work.md`.

## The question

Selective DPO (`gao2025principled`) drops the half of UltraFeedback (UF) pairs with the highest held-out DPO loss,
calling them "beyond the model's capacity". That loss is computed against the label, so it also rises when the label
is wrong, a tie or a close call. Are the dropped pairs hard, or mislabeled? If they are mislabeled, fix them instead of
throwing them away (Audit DPO).

## What we already know

**Experiment 1 (judge panel, 2026-10-04, $3.70; older panel and rubric prompt)** [verified]:
- Unanimous reversals (6 of 6 verdicts): **24.6% [19.2, 31.1]** of hardest-20% non-tie pairs vs **0% [0, 1.9]** of
  the easiest 20%.
- In 82% (40 of 49) of reversals, UF-rejected is the longer answer. Length is the main rival explanation.
- 41 of the 49 reversals are also reversed by at least 3 of 4 other models, GPT-4.1 included.
- Reversals rise with Selective DPO's loss: 14% → 23% → 38% by tertile.

**The 2026-11-10 known-answer check (outside the plan; current panel, $0.87)** [verified]: on clear pairs, unanimous
verdicts were right on 107 of 109. On close pairs labelled by humans, each judge matched the humans 61–63% of the
time, below "pick the longer answer" (65.3%). Details: `docs/protocol.md` §10.

**UF facts that matter** [verified]:
- The UF label is GPT-4's per-response critique score. It goes against GPT-4's own aspect ratings in 4.9% of the
  easiest-20% pairs vs 37.6% of the hardest 20%.
- 16.6% of the dropped half are score ties; their direction is set arbitrarily.
- 10 of UF's 17 generators are Llama-based and one (Bard) is Google, so our Llama and Gemini judges sometimes grade
  their own family.

## What to be careful about

- **"Tautological"** (in-class feedback): "hard" already means the model disagrees with the label, so more
  reversals in the hard set is expected. The result is the *size* and *makeup* of the hard set (mislabeled vs
  contested vs hard), and whether fixing beats dropping.
- **Panel ≠ truth.** Say *panel-reversed* until the author audit agrees. A unanimous flip on a close pair is right
  less often than it looks: the TA's precision depends on how many labels are really wrong, which only the author
  audit can tell (`docs/protocol.md` §8, §10).
- **Prior work to cite, not claim:** Self-Curation (`lee2025preference`, flip-all on UF), Yeh et al.
  (`yeh2024reliable`, `yeh2025clean`), Skywork-Reward-V2 (flipped its discarded pool), Fantastic Bugs
  (`truong2025fantastic`). Selective DPO itself ran a label-flipping baseline on UF (Table 1, "only marginal" gains).
- **Words to avoid:** "first to flip rather than drop"; "small-margin pairs are noise"; "new theory".
- **Before Dec 3 and Feb 1:** re-check the gap against new ICLR 2027 submissions and NeurIPS 2026 workshop papers.
