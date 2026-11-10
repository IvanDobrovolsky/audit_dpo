# Course connections (CS329H, Autumn 2026)

Which parts of the CS329H textbook and lectures the paper should cite, what each one is used for, and which
textbook passages not to copy. The short version is in `docs/research-brief.md` §6; this file is the full list.

- **Textbook:** Truong, Haupt & Koyejo, *Machine Learning from Human Preferences* (MLHP), web edition "Updated
  September 23, 2026" (PDF, 362 pp.), mlhp.stanford.edu.
- **Lectures:** numbers, titles and dates are from the current lecture plan on the course syllabus page
  [verified 2026-11-04]. Earlier versions of this file used the syllabus of 2026-10-03, which gave Lectures 8 and 9
  other titles (see §7).
- **Quotes** below are verbatim from the book text. All quotes in the source course map were machine-checked, and
  the ones used here were re-checked on 2026-10-05 [verified].
- **Section numbers and PDF pages** are [agent-reported]: 11 of 12 spot-checked pages matched, and the twelfth was
  a line-break miss. The online book is still being revised.
- **Re-check of 2026-11-04.** The two textbook sections the submitted plan cites were re-checked against
  mlhp.stanford.edu on 2026-11-04: §1.2 (DPO as Bradley–Terry over the implicit reward) and §2.17 (close
  comparisons carry the most information, and the "it thinks are informative but are not" passage). An older
  downloaded PDF of the book numbers the §2.17 material §3.2 ("Measurement of User Preference Vector"), so cite
  the live site's numbers. Other section numbers in this file were not re-checked.

## 1. How to cite course material

- **Rubric hooks.** The PAP's Overview asks for "Explicit connection to course topics (cite relevant
  lectures/chapters)". Methods, in both the PAP and the manuscript, asks for "Connection to course material". Other
  lines worth quoting are "Consider empirical analysis of existing methods" and "Don't overscope".
- **Section format.** Cite the rendered section number plus the PDF page, e.g. "Truong, Haupt & Koyejo, MLHP,
  §2.20, pp. 134–138". Never cite a chapter number taken from the book's prose or from slide titles, because they
  use an older numbering (see slip 8 in §6).
- **Lecture format.** Cite lectures by number and title, e.g. "Lecture 8 (Alignment in Practice)". A TA answered on
  Ed on 2026-11-04: "Number & title is enough for the pre-analysis plan". Take both from the current lecture plan,
  because slide files and older syllabus versions carry other titles and dates.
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

Lecture numbers and titles below are from the current lecture plan [verified 2026-11-04]. Lectures cited by the
course map:

| Lecture | Title (current lecture plan) | Date |
|---|---|---|
| 2 | Choice and Counterfactuals | Mon Sep 28 |
| 4 | Factor Models and Neural Reward Models | Mon Oct 5 |
| 5 | Parameter Learning from Preferences | Wed Oct 7 |
| 6 | Bayesian Estimation for Preference Models | Mon Oct 12 |
| 7 | Efficient Preference Elicitation | Wed Oct 14 |
| 8 | Alignment in Practice | Mon Oct 19 |
| 9 | Personalization (guest lecture by Alex Nam; slides titled "Pluralistic alignment using personalized reward modeling") | Wed Oct 21 |
| 10 | Active Learning in Robotics (slides titled "Inverse Reinforcement Learning") | Mon Oct 26 |
| 14 | Inversion (Andy Haupt; the lecture plan's earlier title was "style control, surrogates") | Mon Nov 9 |
| 15 | "Parametric Utility Models (bonus)" per the file name; Lecture 14's last slide names the Wed Nov 11 lecture "Bounded rationality" (Modibo Camara), so check which deck is Lecture 15 before citing it | Wed Nov 11 |

The table's lecture column was first drafted from the 2026-10-03 syllabus and has been renamed to these titles. The
mapping of material to Lecture 5 is by the lecture's title only; its slides were not read.

| Paper element | Textbook (section, PDF page) | Lecture | Use in the paper |
|---|---|---|---|
| DPO as Bradley–Terry MLE on β·log π/π_ref; the RLHF KL objective | §1.2 Eqs 1.2–1.3 (pp. 14–15); §1.12; Ex. 1.17.7; §3.7.5 Eq 3.73 (p. 206) | Lecture 5 (Parameter Learning from Preferences); Lecture 8 (Alignment in Practice; notes eq. 4 is the DPO loss) | The loss; signed difficulty; a flipped pair's loss −log(1 − e^(−L)) |
| Item-wise ratings turned into pairs | §1.6.2; §1.10 | Lecture 4 (Factor Models and Neural Reward Models) | How UF's binarized scores produce labels and score ties |
| No ties in BT | §1.4 footnote (p. 18); Cattelan 2012 in §1.16 Further Reading | Lecture 2 (Choice and Counterfactuals; "no ties" assumption) | Score ties are their own stratum |
| Noise interpretations; random vs systematic noise | §1.7.1; §2.9.1 box (p. 94); Ex. 5.17.7 (fatigue vs indifference) | Lecture 6 (Bayesian Estimation for Preference Models) | Random-flip vs length-matched placebos; Prop. 2 |
| Fisher information p(1−p) | §2.4.2.2 (pp. 78–79); §2.17; §2.21 (p. 138) | Lecture 7 (Efficient Preference Elicitation) | The course's prediction; Prop. 1 |
| Selector error under mis-estimated parameters | §2.17 (p. 113); §2.17.1 | Lecture 7 (Efficient Preference Elicitation) | Selective DPO's score depends on the label |
| BALD: model-uncertain vs inherently noisy | §2.19.1–2 (pp. 130–131) | Lecture 10 (Active Learning in Robotics) | Panel strata |
| Active DPO and its failure box | §2.20 (pp. 134–138); box p. 136 | Lecture 10 (Active Learning in Robotics) | The course's selection rule; small-model caveat |
| Labels are behaviour, not preference | §5.7; §4.3.1.1 | after the PAP | Manuscript only: UF and judge labels are model behaviour |
| DPO as aggregation: Borda vs Copeland | §5.3.2 (p. 301) | after the PAP | Manuscript only: hard and soft labels differ exactly on near-ties |
| RLAIF side effects: rubric literalism, judge bias | none | Lecture 8 (Alignment in Practice) | Rubric-free primary judge prompt; author audit |
| Raters disagree; one BT model cannot represent conflicting preferences | none | Lecture 9 (Personalization) | Contested pairs keep their label; cite VPL (`poddar2024personalizing`) |
| Style and length control; partialling out is correlational, so check by rewriting | No section in the book (see §5) | Lecture 14 (Inversion; Nov 9) | Padding probe in the judge checks; Q3 length controls |
| Act only where every frame agrees (unambiguous choice) | none | Lecture 14 (Inversion) | The 6/6 flip rule; contested pairs are incomparable and keep their label (`bernheim2009beyond`) |
| Ratings and rankings of the same pair disagree | none | Lecture 14 (Inversion) | UF's label is a rating, the panel ranks: the rating-frame arm (`bansal2024peering`) |
| Reliability, disattenuation, prediction-powered inference | none | Lecture 14 (Inversion) | Krippendorff α thresholds; ρ_T for judge vs authors; PPI for the Q1 share |

### 3.1 What the submitted plan cites from the course (2026-11-04)

The plan's "Connection to the course" paragraph and its literature review cite only these:

| Course item | What the plan uses it for |
|---|---|
| MLHP §1.2 | DPO applies a Bradley–Terry model to the implicit reward; its gradient grows with how wrongly the model ranks a pair, so a wrong label on a hard pair gets the biggest update in the wrong direction |
| MLHP §2.17 | Comparisons close to 50/50 carry the most information, and a selector with bad parameter estimates picks the wrong items |
| Lecture 8 (Alignment in Practice) | UltraFeedback is RLAIF data; the plan checks for rubric literalism and judge bias with a rubric-free judge prompt and an author audit |
| Lecture 9 (Personalization) | Raters can disagree, and one Bradley–Terry model cannot represent conflicting preferences (cites VPL, `poddar2024personalizing`), so some hard pairs may be contested rather than wrong |

The plan cites the textbook as Truong, Haupt & Koyejo 2025 and does not cite Lectures 5 or 7, the Fisher-information
passages, BALD or Active DPO. Those stay in the table above for the manuscript.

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

## 7. Lecture 8 notes, Lecture 9 slides, learning outcomes and interview bank (added 2026-10-29)

Ivan added four course files to `data/` (git-ignored):
- the Lecture 8 notes, "Alignment in Practice: Where Human Preferences Enter Modern AI Systems", dated
  October 20, 2026;
- the Lecture 9 slides, "Pluralistic alignment using personalized reward modeling", a guest lecture by Alex Nam;
  the file is dated Monday, October 19, while the lecture plan has Lecture 9 on Wed Oct 21;
- the Intended Learning Outcomes (ILOs) for Oct 8–25;
- the AI interview bank.

Quotes below were machine-matched against text extracted from these files [verified].

**Numbering (resolved 2026-11-04).** The 2026-10-03 syllabus had Lecture 8 on Oct 19 as "RLHF" and Lecture 9 on
Oct 21 as "DPO", and the files above carry other dates. The current lecture plan has Lecture 8 (Alignment in
Practice, Mon Oct 19) and Lecture 9 (Personalization, Wed Oct 21). A TA said on Ed on 2026-11-04 that number and
title are enough for the pre-analysis plan, so cite "Lecture 8 (Alignment in Practice)" and "Lecture 9
(Personalization)" and leave out the file dates.

### 7.1 Notation to use (Lecture 8 notes §2.1.2, eqs. 1–4; ILOs 8–9 of Oct 22–25)

| Object | Course symbol | Our use |
|---|---|---|
| Prompt, response | x, y | as is |
| Preferred and rejected response | y_w ("winner"), y_l ("loser") | UF's chosen and rejected answers |
| Policy, reference | π_θ(y \| x); π_ref = "the policy before RL, frozen" | the SFT model is π_ref |
| Bradley–Terry | P(y_w ≻ y_l \| x) = σ(r(x, y_w) − r(x, y_l)) (eq. 1) | |
| DPO loss | L_DPO(θ) = −E log σ(β log π_θ(y_w\|x)/π_ref(y_w\|x) − β log π_θ(y_l\|x)/π_ref(y_l\|x)) (eq. 4) | Experiment 2 (label-swap training) |
| Implicit reward | r̂_θ = β log π_θ/π_ref, "plus a per-prompt constant β log Z(x)" (ILO 9) | |
| Implicit reward margin | m_θ = r̂_θ(x, y_w) − r̂_θ(x, y_l) (ILO 9: "compute implicit rewards and implicit reward margins on small instances") | Selective DPO's score is VL = −log σ(m_θ̂), with θ̂ trained on the other half of the data |

**Name clash.** Selective DPO calls its held-out-trained models "reference models". In the course, the reference is
π_ref, the frozen pre-RL policy. In our text, call Selective DPO's models "held-out DPO policies" or "scoring
policies", and keep "reference" for π_ref.

### 7.2 Our terms mapped to course terms

| Our term so far | Course term | Source |
|---|---|---|
| hard pair / high validation loss | negative held-out implicit reward margin (VL = −log σ(m)) | ILO 9; Lecture 8 eq. 4 |
| LLM judges, judge panel | AI judges; an "LLM judge used as a surrogate for human raters"; a jury ("Juries: reward as a committee.") | Lecture 8 §2.3 and §3.1; ILO 7 |
| unanimity rule | the gated form of a jury (no amount of one juror outweighs a failed check) | Lecture 8 eq. 5 |
| GPT-4 labels in UltraFeedback | RLAIF: "Prompted AI graders replace human raters in RLHF training." The rubric is c | Lecture 8 §2 and §2.3 |
| label depends on how GPT-4 was prompted (research brief §3.8) | rubric literalism; "judge bias propagates"; the labeling guideline | Lecture 8 §2.1.3 and §2.3 side effects; ILO 2 |
| length bias of judges | verbosity bias (ILO 7); reward hacking, "often longer and more confident-sounding, not better" | ILO 7; Lecture 8 §2.1.5 |
| AlpacaEval win rate | "a win rate measures the judge's taste" | Lecture 8 §3.1 |
| validating the judges on RB2 and HS3 | validated "by agreement and calibration against human votes on the same pairs, where agreement alone does not rule out systematic bias" | ILO 7 |
| hidden "Note:" instruction seen by the critique grader | hidden context; one pooled Bradley–Terry reward "cannot represent conflicting preferences" | Lecture 9; ILO 6; `siththaranjan2024distributional` |

### 7.3 Where the course material lands in the paper

- **Why hard pairs matter in training.** The interview bank (block 3, Q5): "BT (and DPO) weight each pair by how
  wrongly it is currently ranked." A pair the policy ranks against its label gets the largest gradient. If that label
  is wrong, DPO pushes hardest in the wrong direction. This is our argument from the course formula, not a measured
  result. It explains why discarding such pairs can help, and why fixing them might help more.
- **The rubric angle.**
  - Lecture 8 lists two side effects of RLAIF: "Rubric literalism. The judge rewards the letter of c, and the policy
    learns the letter of c." and "Judge bias propagates. Whatever the Gen-1 judge likes (length, hedging, a house
    style) is baked into Gen 2 at scale."
  - UltraFeedback is RLAIF data. Research brief §3.8 shows its label follows one grading procedure that saw a hidden
    generation instruction, while GPT-4's own aspect ratings disagree on 37.6% of hard pairs.
  - The notes also say "the guideline, not the labeler, is where most of the preference lives".
- **Personalization (Lecture 9).**
  - The lecture evaluates on UltraFeedback-P, which "Covers helpfulness, honesty, truthfulness, and
    instruction-following". VPL built it from UltraFeedback's aspect ratings: "we use the fine-grained scores over
    different attributes available in the UltraFeedback (UF) dataset to construct different users" (arXiv 2408.10075,
    §7.1) [verified].
  - ILO 6: "one Bradley–Terry reward fitted to pooled comparisons cannot represent conflicting preferences".
  - Pairs where the aspects disagree with the overall label are pooled conflicting preferences, which is one reason a
    pair can look "hard".
  - Cite VPL (`poddar2024personalizing`), PLUS (`nam2025learning`) and DPL (`siththaranjan2024distributional`) as the
    course's pointers. This belongs in the manuscript's discussion, not the headline.
- **Our own evaluation.**
  - Lecture 8: "a win rate measures the judge's taste". Interview bank (block 3, Q6): "Evaluate with an independent
    judge (different family, independently written rubric)".
  - Both support the plan's evaluator from a family used nowhere else, the judge-free co-primary, and the
    rubric-free re-judge proposed in research brief §3.8.
- **Separation vs overfitting (ILO 5).** It defines overfitting as "the training loss keeps falling while the
  validation loss rises". Selective DPO's "validation loss" is a per-pair held-out loss, not this stopping criterion.
  Say so once, to avoid confusion.

## 8. Lectures 14 and 15 (added 2026-11-09)

Read in full from `data/CS329H Lecture 14 -- Inversion.pptx.pdf` (42 slides) and
`data/CS329H Lecture 15 -- Parametric Utility Models (bonus).pptx.pdf` (10 slides). Quotes are copied from the
extracted slide text.

**Lecture 14, "Inversion" (Andy Haupt, Mon Nov 9).** Central question: "How should a system act on what people want
when its measurements of it disagree — with each other, or with our intuitions?" A *frame* is "everything about how
we ask that should not matter for what the person wants": who answers (human rater, LLM judge, the user), the
protocol (rating, ranking), presentation (order, position, length shown) and wording (rubric, prompt). Four tools,
each mapped to the judge panel in `docs/protocol.md` (v1.2, 2026-11-09 additions):

| Tool in the lecture | What it says | Where it lands |
|---|---|---|
| Reliability | Krippendorff's α: "α ≥ 0.80 to rely on the data, α ≥ 0.667 for tentative conclusions"; raw agreement "is inflated / not meaningful"; disattenuated ρT = rhj / √(αh αj) | α thresholds; the judge–human validation chain in the author audit |
| Re-check on human data | "draw small random set of the actual comparisons, get human labels, and recompute the finding"; ≈ 200 comparisons confirm 60% vs 50% | the audit's random component |
| Prediction-powered inference | correct the judge's estimate with its error on a small human-labelled set; active PPI spends labels where the judge is unsure | the Q1 share of mislabeled dropped pairs |
| Robustness: unambiguous choice | "Act only where every frame agrees"; frames "don't get averaged — they get a veto" (Bernheim & Rangel 2009) | the 6/6 flip rule; contested = incomparable |
| Partialling out | Arena style control: length dominates (fitted γ 0.249); but "Partialling out is correlational", so rewrite and re-measure | the padding probe; Q3 |

Also used: Bansal, Dang & Grover (ICLR 2024): ratings and rankings of the same pair disagree, "Each annotator
contradicts itself on 60% of pairs". UF's label is a rating and the panel ranks, so a reversal may be a frame effect
(the rating-frame arm). The judge-bias slide lists position, verbosity (padding), self-preference and assertiveness
(Zheng et al. 2023, Panickssery et al. 2024, Hosking et al. 2024). Pluralism appears as Overton and steerable
pluralism (Sorensen et al., ICML 2024): offer the maximal set when frames disagree.

**Lecture 15, "Parametric Utility Models" (bonus).** Frames that change a person's choice with the menu fixed:
prospect theory, reference dependence, quasi-hyperbolic discounting, temptation, habit formation and the peak-end
rule. Little for the judge panel. At most it supports treating the rating and ranking protocols as frames that can
legitimately differ. Its habit-formation example uses response length (paragraphs) as the outcome, which is
tangential to Q3.
