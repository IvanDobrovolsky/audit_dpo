# Course connections (CS329H, Autumn 2026)

Which parts of the CS329H textbook and lectures the paper should cite, what each one is used for, and which
textbook passages not to copy. The short version is in `docs/research-brief.md` §6; this file is the full list.

- **Textbook:** Truong, Haupt & Koyejo, *Machine Learning from Human Preferences* (MLHP), web edition "Updated
  September 23, 2026" (PDF, 362 pp.), mlhp.stanford.edu.
- **Lectures:** numbers and dates are from the course syllabus of 2026-10-03 [verified].
- **Quotes** below are verbatim from the book text. All quotes in the source course map were machine-checked, and
  the ones used here were re-checked on 2026-10-05 [verified].
- **Section numbers and PDF pages** are [agent-reported]: 11 of 12 spot-checked pages matched, and the twelfth was
  a line-break miss. The online book is still being revised, so re-check every section number against the live
  book just before Nov 4.

## 1. How to cite course material

- **Rubric hooks.** The PAP's Overview asks for "Explicit connection to course topics (cite relevant
  lectures/chapters)". Methods, in both the PAP and the manuscript, asks for "Connection to course material". Other
  lines worth quoting are "Consider empirical analysis of existing methods" and "Don't overscope".
- **Section format.** Cite the rendered section number plus the PDF page, e.g. "Truong, Haupt & Koyejo, MLHP,
  §2.20, pp. 134–138". Never cite a chapter number taken from the book's prose or from slide titles, because they
  use an older numbering (see slip 8 in §6).
- **Lecture format.** Cite lectures as "Lecture N (date)". The titles differ between the syllabus, the course site
  and the slide decks.
- **Timing.** The PAP cites only lectures held before it is due. Lecture 13 falls on Nov 4 itself, so cite the
  book for that material. Lecture 14 (Nov 9, style control) and later go in the manuscript only.
- **No results in the PAP.** The PAP "includes everything except experiments". Any Experiment 2 (label-swap
  training) run made before Nov 4 appears in the PAP only as a feasibility or seed-variance number, never as the
  direction of an effect.

## 2. Where the course stands on our question

- **The course does not answer it.** No textbook passage, slide or reading says whether hard or small-margin pairs
  help or hurt DPO, whether they are mislabelled, or whether to keep, fix or drop them. The Conclusion names no open
  problem about margins or data selection. So the paper must not claim that the book names our gap.
- **The course predicts that close calls are informative.** Treat this as the prediction the study tests, not as an
  opponent. Prop. 1 places it on the latent margin, with label flips.
  - Fisher information: comparisons with p ≈ 0.5 carry the most information (§2.4.2.2; §2.17; §2.21, p. 138:
    "close competitions reveal more than blowouts").
  - Active DPO (§2.20, pp. 134–138) picks pairs by p(1−p)-weighted D-optimal design, i.e. small *implicit* margin
    times feature novelty.
- **The book lists the conditions under which its own prediction can fail.** Each one maps onto the design:

| Book's caveat | Where | Use in the paper |
|---|---|---|
| A selector with mis-estimated parameters asks about items "it thinks are informative but are not" | §2.17 (p. 113) | Selective DPO's difficulty score is computed against the given label, so a wrong label can make a pair look hard |
| The Fisher criterion can be wrong under misspecification | §2.17.1 | Same argument, for the BT model itself |
| Model-uncertain comparisons vs "inherently noisy comparisons" (the BALD split) | §2.19.1–2 (pp. 130–131) | Strata: confirmed-hard vs judge-contested or tied vs reversed |
| Box "When the Log-Linear Policy Assumption Fails": small models, and policies far from the reference | §2.20.3 (p. 136) | Caveat for results at 0.6B and 1.7B |
| No indifference is modelled | §1.4 footnote (p. 18) | Score ties fall outside BT, so they form their own stratum and are never flipped |

## 3. Anchor table

| Paper element | Textbook (section, PDF page) | Lecture | Use in the paper |
|---|---|---|---|
| DPO as Bradley–Terry MLE on β·log π/π_ref; the RLHF KL objective | §1.2 Eqs 1.2–1.3 (pp. 14–15); §1.12; Ex. 1.17.7; §3.7.5 Eq 3.73 (p. 206) | Lecture 8 (Oct 19, RLHF); Lecture 9 (Oct 21, DPO) | The loss; signed difficulty; a flipped pair's loss −log(1 − e^(−L)) |
| Item-wise ratings turned into pairs | §1.6.2; §1.10 | Lecture 4 (Oct 5, factor models) | How UF's binarized scores produce labels and score ties |
| No ties in BT | §1.4 footnote (p. 18); Cattelan 2012 in §1.16 Further Reading | Lecture 2 (Sep 28, "no ties" assumption) | Score ties are their own stratum |
| Noise interpretations; random vs systematic noise | §1.7.1; §2.9.1 box (p. 94); Ex. 5.17.7 (fatigue vs indifference) | Lecture 6 (Oct 12) | Random-flip vs length-matched placebos; Prop. 2 |
| Fisher information p(1−p) | §2.4.2.2 (pp. 78–79); §2.17; §2.21 (p. 138) | Lecture 7 (Oct 14) | The course's prediction; Prop. 1 |
| Selector error under mis-estimated parameters | §2.17 (p. 113); §2.17.1 | Lecture 7 (Oct 14) | Selective DPO's score depends on the label |
| BALD: model-uncertain vs inherently noisy | §2.19.1–2 (pp. 130–131) | Lecture 10 (Oct 26) | Panel strata |
| Active DPO and its failure box | §2.20 (pp. 134–138); box p. 136 | Lecture 10 (Oct 26) | The course's selection rule; small-model caveat |
| Labels are behaviour, not preference | §5.7; §4.3.1.1 | after the PAP | Manuscript only: UF and judge labels are model behaviour |
| DPO as aggregation: Borda vs Copeland | §5.3.2 (p. 301) | after the PAP | Manuscript only: hard and soft labels differ exactly on near-ties |
| Style and length control | No section in the book (see §5) | Lecture 14 (Nov 9, style control, surrogates) | Manuscript only for the lecture; take the method from primary papers |

## 4. Literature the course points to

Each reference is listed once, by its key in `docs/references.bib`. References already in `docs/research-brief.md`
§7 are not repeated.

| Reference | Why it matters | Status |
|---|---|---|
| Kveton et al. 2025 (`kveton2025active`) | The source of the book's Active DPO; §2.20 does not cite it. Cite it for the algorithm and the guarantee | ID confirmed |
| Ji, He & Gu 2024 (`ji2024reinforcement`) | A different method also called "ADPO": it queries labels only for *small* implicit-margin pairs. Always name methods by author and year | ID confirmed |
| Muldrew et al. 2024 (`muldrew2024active`) | Reported to select *large* implicit margins, so the margin dispute recurs inside active DPO (one line in related work) | Direction [agent-reported]; re-read before citing |
| Davidson 1970 (`davidson1970extending`) | BT with ties | DOI confirmed |
| Rao & Kupper 1967 (`rao1967ties`) | Threshold tie model | DOI confirmed |
| Cattelan 2012 (`cattelan2012models`) | The course's only pointer to tie models (§1.16) | DOI confirmed; whether it covers the Davidson and Rao–Kupper models is unchecked |
| Siththaranjan, Laidlaw & Hadfield-Menell 2023 (`siththaranjan2024distributional`) | Thm 3.1 (DPO orders responses by Borda score); hidden context, i.e. the multi-annotator regime we scope out | ID confirmed |
| Kleinberg, Ludwig, Mullainathan & Raghavan (`kleinberg2023inversion`) | Labels are behaviour (course reading) | DOI confirmed |
| Rafailov et al. 2023 (`rafailov2023direct`) | DPO itself, and the direction of β | ID confirmed |

## 5. Wording the course forces on us

- **"Signal, not noise."** The Conclusion (p. 338) says "Annotator disagreement is signal, not noise."
  - UF has one labeller (GPT-4), so a judge panel disagreeing with a UF label points to labeller error or
    ambiguity, not to variation between annotators.
  - Never write "small-margin pairs are noise". Write "labeller error".
  - Scope out multi-annotator human data, citing Siththaranjan et al. 2023 for that regime.
- **"Hard" has three meanings.** Define it on first use.
  - The book's Rasch "hard items" have a low success probability (§2.17: "Asking only easy or only hard items gives
    near-deterministic responses that teach little").
  - In the margin literature, "hard" means a close call (p ≈ 0.5); call that "small-margin".
  - In this paper, "hard" means late in Selective DPO's learning order.
- **Borda, not proportional.** §5.3.2 (p. 301) says soft (BT-sampled) labels target a Borda-type ranking and hard
  argmax labels target pairwise majority (Copeland). The two differ exactly on near-tie pairs. Write "orders
  responses by Borda score", never "proportional to", and cite Siththaranjan et al. 2023, Thm 3.1.
- **Length and style control.** The Introduction (p. 9) promises style control for Ch. 4, but no such section
  exists. Lecture 14 (Nov 9) comes after the PAP.
  - Take the method from primary papers. Pick one now and pre-register it: LC-AlpacaEval's GLM or LMSYS style
    control.
  - Motivate it from the course: the §2.9.1 box on random vs systematic noise (verbosity); Ch. 4's inversion
    problem, whose worked example is review length as a proxy for quality; and the Conclusion's passages on
    length bias.

## 6. Textbook slips not to copy

Each slip below is [agent-reported], but each has a verified quote. Whether to report them politely on Ed is the
team's call.

| # | Where | What the book says | The problem | Do instead |
|---|---|---|---|---|
| 1 | §2.9.3 "Common Pitfall" box, item (3), p. 98 | β: "too small and the model barely moves; too large and it overfits to noisy labels" | Gives β the opposite way to §1.2 and Eq 3.73, where a larger β means stronger anchoring to π_ref | For β, cite §1.2, Eq 3.73 and Rafailov et al. |
| 2 | §5.3.2, p. 301 | "DPO finds a policy that upweights responses proportionally to their Borda scores" | The theorem gives only the ordering, and the proof sketch has an orientation slip | "Orders responses by Borda score" (Siththaranjan Thm 3.1) |
| 3 | §1.6.2, p. 22 | "the difference of two logistic random variables is also logistic" | False. The difference of two i.i.d. **Gumbel** variables is logistic, as §1.8 says | Derive BT from Gumbel noise |
| 4 | §3.7.5, p. 207 | With G = 2, GRPO's advantage is "∝ r_φ(x, y_1) − r_φ(x, y_2)" | False under the book's own z-scoring: the advantages are ±1 for any nonzero margin | Don't cite it |
| 5 | §2.13, p. 100 | "Davidson (1970) developed Bayesian approaches for paired comparisons" | Davidson 1970 is the BT-with-ties paper | Cite Davidson by its title, for ties |
| 6 | §2.20.3–2.20.4 | The ADPO probability; the bound "matches the minimax optimal rate" | The probability drops π_ref, and "minimax optimal" misstates Kveton's bound | Cite Kveton et al. 2025 directly |
| 7 | Ch. 4 and Ch. 5 bibliographies | Citations for the inversion problem, Jury Learning and Conitzer et al. | The inversion problem is credited to the wrong Kleinberg paper; Jury Learning has the wrong authors; Conitzer et al. has the wrong arXiv ID | Kleinberg, Ludwig, Mullainathan & Raghavan (PPS); Jury Learning is arXiv 2202.02950; Conitzer et al. is 2404.10271, not 2404.16412 |
| 8 | Prose cross-references | "Chapter 3", "Chapter 6", "Chapter 7" | Stale numbering: the elicitation sections are printed as §2.16–2.25 but called "Chapter 3" elsewhere, and there is no Chapter 7 | Cite rendered section numbers only |
