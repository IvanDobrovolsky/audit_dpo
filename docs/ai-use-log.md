# AI-use log

A factual record that supports the three AI disclosures CS329H requires with the final submission. The three are a
150-word statement on how plagiarism, bias and inaccuracies were found and handled; a 150-word reflection on how
and why AI tools were used; and a 150-word impact statement. Missing any of them costs 10% of the course grade. The
team writes all three statements and all paper text; this log only supplies the facts. It starts on 2026-09-30;
add to it as work continues (§6).

## 1. Tools

| Tool | Role | Used for |
|---|---|---|
| **Claude Code** (Anthropic), often running several subagents in parallel through scripted workflows | Research and engineering assistant | Literature searches and verification; mapping the course material; drafting and reviewing the study design and the judge protocol; provider and cost research; code (`audit_dpo/`, `experiment_*/`, `tests/`); data processing and recomputation; running Experiment 1 under hard spending caps; consolidating notes into `docs/` |
| **Gemini Deep Research** (Google) | Independent second opinion on the literature | One report and six follow-up questions on 2026-10-01. A team member ran it from a prompt Claude drafted |
| **Elicit** | Independent second opinion on the literature | Two searches on 2026-10-01 (11 and 19 papers), exported as CSV. A team member ran them |
| **LLM judges via OpenRouter** | Research instruments, not assistants: their A/B verdicts are the data of Experiment 1 | J1 Mistral-Small-3.2-24B-Instruct-2506 (BF16, Parasail); J2 Claude Haiku 4.5 (routed to Anthropic); J3 Llama-3.3-70B-Instruct (BF16, Novita). Cross-check models: Claude Sonnet 5, GPT-4.1, Gemini 3.1 Flash-Lite, GLM-4.5-Air |

Non-AI services the agents used: arXiv HTML and other full texts fetched with `curl`; Crossref for DOIs; Google
Scholar through SerpAPI (free tier) for a cited-by sweep; Hugging Face for pinned datasets and tokenizer files.

## 2. What AI did and did not do

- **Did:** searched and screened literature; checked quotes and numbers against full texts and raw data; drafted
  design options, protocols and planning notes; attacked those drafts in adversarial reviews; wrote and tested the
  code; ran Experiment 1 and its cross-check; computed every reported statistic from the logged raw outputs.
- **Did not:** write paper text, which the team writes; make final decisions. Agents propose, and the team
  approves the design, the title and anything that spends money or leaves the machine.
- **Human labels: only the authors' audit.** As the plan commits (§3.3), the three authors label 100 pairs blind as a
  small check of the judge panel; no crowdworkers and no participants outside the team. No AI tool is used for that
  labelling, and no AI tool was used to collect or simulate human annotations. Every other label comes from public
  datasets, the LLM judges or reward models.

## 3. How AI outputs were verified

| Method | What it means here | Example |
|---|---|---|
| Labels on every claim | Each claim in the planning notes is marked **[verified]** (re-read in the source or recomputed from raw data) or **[agent-reported]**. Agent-reported claims are re-checked before use | `docs/research-brief.md` keeps the labels where they matter for the paper |
| Machine-checked quotes | Paper quotes come from full texts fetched with `curl` and stored with line numbers, not from summaries. Course quotes were string-matched against the local textbook text | All 327 course-map quotes matched verbatim; 11 of 12 spot-checked page numbers matched (the twelfth was a line-break miss) |
| Recomputation from raw data | Numbers are recomputed from the pinned files, whose SHA-256 hashes are checked on load (`audit_dpo/constants.yaml`) | Frame N = 60,679, the slice composition and the tie counts were all recomputed on 2026-10-04; the example pairs in `docs/examples.md` were re-checked on 2026-10-05 |
| Adversarial review | Critic agents and simulated hostile reviewers attack each draft; protocol sections were cross-critiqued; one literature round was run blind (the agents were not shown earlier findings) | Four simulated reviewers on novelty; six protocol section drafts, five cross-critiques and three reviews; three reviews of providers (cost and security, determinism, methodology) |
| Independent channels | The same question goes to Claude, Gemini Deep Research and Elicit, and their answers are compared | All three found no study that does the planned experiment (2026-10-02) |
| Instrument checks | LLM judges are measured, not trusted | Experiment 1 re-sent the three judges' prompts (96–100% identical answers at temperature 0) and had four other models judge the same pairs (`experiment_01_judge_panel/results/crosscheck_summary.md`) |

**Errors the checks caught** (useful for the plagiarism, bias and inaccuracy statement):
- An agent note said Selective DPO's label-flip test used UltraFeedback. The paper's Fig. 4a caption shows
  Argilla-dpo-mix-7k on Mistral-7B.
- That correction was itself incomplete. On 2026-10-19 a review agent found, and Claude checked in the paper's text,
  that Selective DPO's Table 1 (on UltraFeedback-binarized) also has a label-flipping baseline (Wang et al. 2024a)
  with marginal gains. The notes had said its only flip test was not on UltraFeedback.
- Gemini misread "20% UF ties". The published figure is 12.1% (Guo et al., *TODO: Enhancing LLM Alignment with
  Ternary Preferences*, ICLR 2025, Table 6). It also misquoted two numbers from
  Hossain et al. (2609.22512) and returned four irrelevant keyword matches.
- Gemini credited Guo et al. (TODO) with a "tie ratio 0.2" and a claim that DPO "mathematically fails". The 0.2 is a
  mix the authors constructed, and the quote is not in the paper.
- Elicit coded two papers weakly, from their abstracts only.
- An agent counted 12 of UF's 17 generators as LLaMA-series; the correct count is 10.
- A judge error correlation of "about 0.07" was reported as one model's figure. It is in fact Hossain et al.'s
  average between frontier judges and weak 4-bit open judges, on RewardBench only.
- Recomputation corrected a correlation range (−0.21 to −0.34, not −0.35) and a length-gap summary that did not
  hold for one of Selective DPO's four orderings.
- Eight textbook slips were found and are listed so they are not copied (`docs/course-connections.md` §6).
- arXiv IDs an agent supplied from memory are treated as unverified until fetched.
- Search recall: a blind literature round (agents not shown earlier findings) rediscovered about 57% of the
  earlier rounds' key items, including 9 of the 13 closest works. One search of any kind misses a lot, which is why
  several independent searches were run.

**Attribution.**
- Sub-claims that earlier work already made are credited to it, not claimed (`docs/research-brief.md` §2).
- Prop. 2 is credited to classical noise-rate identities (Natarajan et al. 2013; van Rooyen et al. 2015; Raykar &
  Yu 2012; Menon et al. 2015; Beigman Klebanov & Beigman 2009).
- Overclaiming words such as "first …" are on a banned-wording list.

## 4. Dated log

**2026-09-30**
- Course map: eight Claude Code subagents read the MLHP textbook (web edition and PDF), the slide decks, the lecture
  decks, the syllabus and past reading lists. All 327 quoted passages were machine-checked. Result:
  `docs/course-connections.md`.
- Literature novelty review, rounds 1–2: four per-paper audits (21 papers), five sweeps (citation graph,
  vocabulary, audit claims, adjacent fields, venues), 12 verifier reports and four simulated hostile reviewers.
  Round 2 closed 22 gaps that a critic agent raised, and verifiers re-read ten papers. Wibisono et al. (NeurIPS
  2026) was read in full in its DATA-FM workshop version.
- Study design: subagents drafted candidate designs, attacked one another's drafts, and scored them. The team chose
  the label-swap design. An agent checked the algebra of the two propositions, whose proofs the team writes.

**2026-10-01**
- Novelty round 3 on the label-swap claim: six new hunts and eight full-text verifications. It produced the gap
  sentence and the closest-works table.
- Novelty round 4, blind: six hunter agents not shown earlier findings; verifiers re-read eleven candidates in full.
  No pre-emption was found.
- Gemini Deep Research (report plus follow-ups) and Elicit (two searches), run by a team member. Claude subagents
  checked every returned paper against the reference ledger and against fetched full texts (two were abstract-only).

**2026-10-02**
- Claude compared the three independent searches. All three agree that no study does the planned experiment. Four
  design changes followed: a third judge; 6/6 unanimity with a judge-contested stratum; the fix vs keep vs discard
  headline; and Prop. 2 credited to classical identities.
- Third-judge selection from fetched papers and live API listings (J3 Llama-3.3-70B-Instruct; backup GLM-4.5-Air).
- Judge-panel protocol v1 drafted: six section drafts, five cross-critiques and three reviews, merged into one
  pre-registration draft. A judge's retirement status was re-checked on the vendor's documentation page.

**2026-10-03**
- Provider review: fact-finding on five provider groups and three reviews (cost and security, determinism,
  methodology). API keys were used only on free metadata endpoints; nothing was bought or generated.

**2026-10-04**
- Protocol v1.1 and a plan update drafted (`docs/protocol.md`).
- Pinned datasets checked by SHA-256 (UF-binarized, RewardBench 2, HelpSteer3, Selective DPO's ordering), and the
  planning numbers recomputed from raw data.
- Google Scholar cited-by sweep through SerpAPI: 21 requests sent, 20 consumed, $0. Of 105 citer records, 52 were
  new to the ledger and none pre-empts the study. A scan found no API key in any saved file.
- Code and tests written: `audit_dpo/` (sampling, rendering, parsing, formulas, frame, token counts),
  `tests/`, `experiment_01_judge_panel/prepare_*.py`, `Makefile`.
- **Experiment 1 (judge panel)** run through a Claude Code workflow at 21:59 PT.
  - The template and inputs were frozen and hashed before the first paid call (`experiment_01_judge_panel/results/freeze_record.json`).
  - 3 judges × 2 orders × 517 items = 3,102 calls, at a cost of $1.72 against a $6.00 ledger cap.
  - Deviations were logged, including J2 being called through OpenRouter instead of Anthropic Message Batches.
- Experiment 1 cross-check: a re-run of the three judges, and four other models on 150 items. It cost $1.98 against
  a $2.00 cap.

**2026-10-05**
- The repository was reorganized into the team layout, and planning notes were consolidated into `docs/` by Claude
  Code subagents.
- The example pairs, the rendered judge prompt and the textbook quotes were re-checked against the pinned data and
  the book text.

**2026-10-06**
- Claude Code finished the consolidation: duplicated planning text was replaced by pointers, superseded drafts and
  scratch run outputs were deleted (the raw logs are kept in `raw/`), and the checks
  were re-run: 161 tests passed, Experiment 1's metrics were reproduced byte-identically from the archived logs, and
  a key-leak scan of every file to be committed found nothing.

**2026-10-08**
- At the team's request, Claude Code moved the experiment, its code and all notes into one folder
  (``) with a single top-level README; the checks were re-run with the same results.

**2026-10-12**
- After course-staff feedback, Claude Code read Selective DPO's definition of difficulty and the Fantastic Bugs paper
  (arXiv 2511.16842) from their full texts, and added the paper to the references.
- Exploratory follow-up analysis (`experiment_01_judge_panel/analyze_loss.py`, $0): tests and readout rules written down before the
  results were seen. A Claude Code workflow then ran three independent checks: a blind re-implementation (matched
  every number), a code review (no error changing any number) and a skeptic review, whose objections narrowed the
  wording (the loss tracks unreliable labels; it is not shown to ignore genuine difficulty).

**2026-10-15 – 10-16**
- Claude Code agents read 51 Stanford CS224R final-project reports for overlap and usable baselines (no overlap found).
- Claude Code drafted the author-audit protocol (`docs/protocol.md` §6), which three reviewer agents attacked before
  a revised draft.
- At the team's request, Claude Code agents judged 100 Experiment 1 pairs blind (UF label, scores and panel verdict
  hidden; A/B balanced; 20 re-judged with the order swapped). This is one more LLM judgment, from the same family as
  J2, not a human check. Item-level results are kept in the git-ignored `runs/` folder.

**2026-10-21**
- Claude Code wrote `experiment_03_length_vs_hardness/length_vs_hardness.py`, which counts length against three notions of difficulty from
  released files (Selective DPO's losses, GPT-4's score gap and HelpSteer3's preference strength). It involves no
  training and no API calls, and its charts were published to a private dashboard for the team.
- Claude Code pulled Selective DPO's public ICML 2025 reviews from OpenReview. It quoted them in
  `docs/research-brief.md` §3.7 after a machine check of every quote against the API text and the arXiv HTML. It
  also recomputed the paper's Appendix E.1 length comparison from the released orderings; the recompute disagrees
  with the appendix.

**2026-10-24 – 10-25**
- Claude Code agents gathered sources on the cost of human preference data and on rescuing hard pairs, and ran a free
  local analysis that splits Selective DPO's discarded half into ties, quiet, loud-against and loud-agree pairs. A
  verifier agent re-fetched every quote, and a skeptic agent recomputed the analysis with its own code; Claude
  recomputed the four-way split. Outputs are in the git-ignored `runs/length-rescue-2026-10-22/`.
- At Ivan's request, Claude Code drafted a revised abstract that addresses the lecture and course-staff feedback.
  The team edits and submits it.
- At Ivan's request, Claude Code added length as a proposed second research question to `docs/plan.md` (§1, §3.6,
  §4 length runs, §7 contrasts L1–L3, §9 budget line, decisions 18–19). The team decides whether to adopt it.

**2026-10-27 – 10-29**
- Claude Code checked Ivan's rubric question. A literature agent swept prior work, and a skeptic agent recomputed the
  numbers; Claude recomputed the key numbers and re-fetched UltraFeedback's annotation code (`docs/research-brief.md`
  §3.8). The checks also corrected the title and sample size of `zhang2026quality`.
- Claude Code added the course's project guidance to `docs/course-project-guidance.md`. At Ivan's request, it
  drafted the pre-analysis plan's Overview & Motivation (`docs/pap-overview-draft.md`), which Ivan edits and owns.
- At Ivan's request, Claude Code restructured the repo:
  - shared package `audit_dpo/`, one folder per experiment, `tests/` and `docs/`, all at the root;
  - added ruff for Google-style checks, and reformatted the code with it;
  - wrote `docs/code-guidelines.md` and the experiment READMEs.

  Checks: all 161 tests pass, and `make reproduce` and the length counts match the archived results byte for byte,
  including from a clean copy with a fresh environment. The only regenerated file is
  `experiment_01_judge_panel/results/loss_vs_panel.md`, whose header names the script's new path.
- Claude Code read the course files Ivan added to `data/`: the Lecture 8 notes, the Lecture 9 slides, the learning
  outcomes and the interview bank. It mapped the project's terms and notation onto the course's
  (`docs/course-connections.md` §7), with every quote machine-matched against the extracted text. It checked the DPO
  paper link and added two personalization references after checking them on arXiv.
- At Ivan's request, Claude Code drafted his pre-analysis-plan sections, Overview & Motivation and Methods §3.1
  (`docs/pap-ivan-draft.md`), from the repo's checked numbers. Ivan edits and owns the final text.
- Claude Code agents searched prior work on pluralism in human feedback, on separating label errors from
  disagreement, and on wrong preference labels. Checker agents re-fetched the sources
  (`runs/pluralism-literature-2026-10-30/`). Claude verified the closest paper (Yeh et al. 2024, v1) itself. That
  check corrected our record of Self-Curation's flip result: no significant gain on UF, not "helped on UF".
- Claude Code agents found where the four closest papers were published and collected their public reviews
  (`runs/peer-reviews-2026-10-31/`). Claude machine-checked the key quotes and ratings itself and added the findings to
  `docs/research-brief.md` §3.10 and to the bib.

**2026-11-02 – 11-04**
- At Ivan's request, Claude Code reviewed the team's pre-analysis-plan draft. It aligned the methods with the overview
  (judge panel, unanimity rule, training arms with placebo controls, 0.6B scale, compute estimate), drafted a
  related-work paragraph on wrong labels, and compiled the result (`paper/neurips_2026.tex`). The team edits and owns
  the final text.
- On 2026-11-04 Claude Code reviewed the plan's PDF in several rounds and suggested paste-ready LaTeX fixes, which
  Ivan rewrote and pasted. It drafted sentences of the abstract, the pluralism sentence in §3.3 and the lecture
  references, and checked the textbook section numbers against mlhp.stanford.edu. It checked every citation key
  against the bib, fixed one entry (Chowdhury et al., now its ICML 2024 version) and priced the judge panel from
  OpenRouter and xAI list prices. At Ivan's request it ran five Pangram AI-detection checks on abstract drafts:
  sentences Claude had drafted were flagged as AI, and the versions Ivan rewrote scored mostly human. The team
  submitted the plan on 2026-11-04 without the three AI-use disclosures; whether the plan needed them is open.
  The LaTeX source lives in Overleaf, so `paper/` was removed from the repo on 2026-11-06.

**2026-11-07 – 11-09**
- At Wen's request, Claude Code fixed a silent gap in Experiment 3's task/chat split. The six raw
  `openbmb/UltraFeedback` files that give each prompt's source were neither pinned nor downloaded. On a fresh clone,
  `length_vs_hardness.py` therefore labelled every pair "chat" (0 task pairs instead of 22,154) without an error.
- Claude Code pinned the six files in `audit_dpo/constants.yaml`, with checksums matched against Hugging Face's own
  file hashes. It moved the lookup into `audit_dpo/uf_source.py`, which stops with an error when a file or a prompt is
  missing, and added `tests/test_uf_source.py`.
- Checks: all 171 tests pass; the recomputed `results/length_vs_hardness.json` is unchanged; `make reproduce` still
  matches. Review agents checked the code and the tests and found no error that changes any number; their notes led
  to comment fixes and one stricter check.
  - A mutation check broke the code in 24 small ways: the tests caught 23, and the one survivor is unreachable code.
  - Wen approved each step.

**2026-11-06 – 11-09**
- At Ivan's request, Claude Code agents rewrote `docs/plan.md`, `docs/protocol.md`, `docs/providers.md` and three
  research docs to match the submitted plan. Claude checked the diffs, section references and `make check`.
- Claude Code read the course staff's Ed answer, CS 321M lectures 7–9 and textbook chapter 5 (an agent extracted
  techniques; Claude machine-checked the quotes), the LLJ Cards paper (arXiv 2609.24516) and CS329H lectures 14–15,
  and added their methods to the protocol. Five references were added with metadata from the ACL Anthology, Crossref
  and PMLR.
- Claude Code drafted the judge-panel v2.0 prompt files, their pins in `audit_dpo/constants.yaml`, the loader
  `audit_dpo/prompts.py` and its tests. Ivan approved and froze the prompt texts on 2026-11-09.

**2026-11-10**
- Claude Code wrote the Stage 1 judge-panel calibration code: `audit_dpo/openrouter.py` (pins, ledger guard, raw log,
  caller), `audit_dpo/panel.py` (requests), `audit_dpo/panel_metrics.py` (metrics, gates, decision rules),
  `experiment_01_judge_panel/calibrate_panel.py` and three test files, and moved the battery draw in
  `audit_dpo/pipeline.py` into `sample_battery()` (outputs checked byte-identical before and after). It proposed the
  OpenRouter pins in `audit_dpo/constants.yaml` (`panel_v2_judges`, `stage1`) from OpenRouter's public model,
  endpoint and ZDR listings, fetched without a key. It ran the offline dry-run builds only; no paid call was made.
  Ivan approved the pins and caps on 2026-11-10, with Llama 3.3 moved to the fp8 endpoint at the plan's price.

**2026-11-09 – 11-11**
- At Wen's request, Claude Code wrote the training subsets for the length arms: `audit_dpo/subsets.py`,
  `experiment_03_length_vs_hardness/build_subsets.py`, `tests/test_subsets.py` and a `length_subsets` block in
  `audit_dpo/constants.yaml`. Where the plan is silent, it filled in defaults that the team still has to approve
  (listed in the Experiment 3 README). No training, no API calls, $0.
- Checks: 28 new tests (all 243 tests pass); a mutation check caught 29 of 29 deliberate breaks; a separate agent
  rebuilt the four subsets from the written rules alone and matched them pair for pair. The tests also showed that
  Easy-Len-50 has exactly 30,340 pairs only because one length group has an odd size; a test now confirms that the
  build stops otherwise.
- Wen approved each step.

**2026-11-22**
- At Ivan's request, Claude Code cut the docs back to the submitted plan. `docs/protocol.md` (978 → about 200
  lines), `docs/plan.md` and `docs/research-brief.md` were rewritten; `docs/providers.md`, `docs/examples.md`,
  `docs/course-connections.md` and `docs/course-project-guidance.md` were moved out of the repo. All originals are
  kept in the git-ignored `runs/archive-docs-2026-11-22/`; links above to the moved files point there. The new
  protocol keeps the agreement and aggregation methods from CS329H Lectures 14 and 16 (unanimity as unambiguous
  choice, Krippendorff's α thresholds, the reliability chain, PPI, "DPO is Borda"), checked against the lecture PDFs.
  The numbers of the 2026-11-10 known-answer check were re-read from `runs/stage1a-2026-11-10/` and its committed
  summary (since removed). Code comments that
  cite old section numbers now say "protocol v1.2 §N"; no code logic changed. Two references were added to
  `docs/references.bib` (`gwet2008computing`, `shirali2025direct`), with metadata checked on Crossref and arXiv.

**2026-11-22 – 11-23**
- At Ivan's request, a Claude Code workflow of 10 agents reviewed the frozen judge prompt (`pairwise_main`, which
  Claude had drafted). Inputs: the TA's Ed advice, CS 321M lectures 7–10 (downloaded from the public course doc),
  CS329H lectures 8, 9 and 14–16, published judge-prompt studies fetched as full text, and the raw logs of the
  2026-11-10 known-answer check.
  Steps: four evidence agents, a draft, three adversarial critics, a machine check of all 131 quotes (126 exact,
  5 text-extraction differences) and a final edit. Claude then recomputed the key numbers from the raw logs and the
  pinned frame. No paid calls. The report is in the git-ignored `runs/prompt-review-2026-11-22/report.md`.

**2026-11-23**
- At Ivan's request, Claude Code agents removed the judge-panel scaffolding that Claude had drafted (none of it is
  in the submitted plan), and rebuilt the panel code and docs from two sources only: the submitted pre-analysis plan
  and the prompt review that applied the TA's Ed advice. No paid calls were made.
- **Removed:** the calibration stages with their pass/fail gates, kill criteria and claim ladder; the calibration
  battery (RewardBench 2, HelpSteer3 and tie pairs, the padding probe, the rating-frame and rubric arms);
  self-preference family tags; the v1.1 cost ledger and token-count planners. This covers
  `experiment_01_judge_panel/calibrate_panel.py`, the three `prepare_*.py` scripts, the committed summary of the
  2026-11-10 known-answer check (`results/stage1_summary.*`), the modules and tests that served only them, and the
  `make dryrun` and `make ledger` targets, and the prompt files `pointwise_main.txt` and `padding_filler.txt`.
- **Kept:** the frozen prompt, its system message and its two rewordings (unchanged bytes), the pinned OpenRouter
  caller with its spending ledger and raw log, Experiment 1's record, and Wen's length-subset code.
- **Rebuilt:** `experiment_01_judge_panel/judge_panel.py` (`build`, `run`, `score`, `audit-sheet`, `audit-score`)
  with shared modules for requests, agreement statistics, scoring and the author audit, and their tests.
- **Docs:** rewrote `docs/protocol.md` (v3.0), `docs/plan.md`, `docs/research-brief.md`, `README.md` and
  `experiment_01_judge_panel/README.md`. The 2026-11-10 check is now one paragraph in protocol §10, marked as outside
  the plan, with the two bars it missed. Its raw logs stay in the git-ignored `runs/stage1a-2026-11-10/`.
- **Checks on the docs:** Claude recomputed the counts they cite (N, H50, E20, score ties, the length base rate) from
  the pinned files, and the 2026-11-10 numbers from the raw log with the review's read-only script. It also
  estimated the census cost from the 2026-11-10 token counts (about $51, against the plan's $80), and checked every
  quote of the plan and the TA against the source texts and every path the docs name.
- **Checks on the code** [agent-reported by the code agent]: `make check` (193 tests), `make reproduce`
  (byte-identical), `make length`, `experiment_03_length_vs_hardness/build_subsets.py --check` and a $0 census dry
  build all passed. Two behaviour changes to the kept OpenRouter caller (`audit_dpo/openrouter.py`): a retry after a
  timeout now reserves another worst case first, because the timed-out call may have been billed; and the raw log
  stores the SHA-256 of each request body instead of the body, which is rebuilt from the pinned data.

**2026-11-23 (review fixes)**
- At Ivan's request, a Claude Code workflow reviewed the rebuilt judge-panel code and docs against the plan, the TA's
  advice and the prompt review, through four lenses (fidelity to the plan, statistics, paid-run safety, repo
  integrity), and a fixer agent checked each finding and applied the fixes. No paid calls; no change to the frozen
  prompts or to Experiment 1's record.
- **Design points now explicit:** UF score ties follow the plan's flip rule (`judge_panel.flip_ties: true`; a team
  decision, plan §8, with both lists written); Q1 is reported over all pairs (the headline), non-tie pairs and ties,
  with the Missing bounds; report-only splits by score gap, longer answer, source and UF's own aspect ratings
  (prompt review, decision 4); the author audit adds 5 H50 confirmed pairs and agreement with the judges as raters.
- **Safety and blinding:** `run` refuses a non-finite cap, an untracked or changed code file and a second paid run at
  the same time, and stops at the approval's expiry; flip lists are written only for a complete census; the wording
  and audit scores refuse a census raw log that changed after their draw; census results need `--unblind`; audit ids
  and A/B orders use a secret salt; the authors' instructions show the judges' system message.
- **Numbers recomputed from the pinned files** [verified]: UF's fine-grained ratings reverse the label in 26.3% of
  H50 non-tie pairs, 4.9% of E20 and 8.6% of the kept half; 49.9% of H50 non-tie pairs have a score gap of 1 or
  less; FLAN and FalseQA are 45.4% of H50; FalseQA records carry no reference answers; UF-rejected is longer in 47.7%
  of H50 non-tie pairs of unequal length.
- **Checks:** `make check`, `make reproduce` (byte-identical), `make length`, `build_subsets.py --check` and the $0
  census dry build (the same cost estimate as before the fixes: $51.28 point, $247.23 worst case) all pass.

**2026-11-23 (test suite)**
- At Ivan's request, Claude Code agents cut the team's own tests from 204 to 73, keeping the ones that protect the
  flip rule and classes, the agreement statistics, the paid-run guards, the author audit, the frame and sampling, the
  parser, the prompts, the wording check and each fixed bug. Wen's `test_subsets.py` and `test_uf_source.py` are
  unchanged. No paid calls; the tests make no network calls and read no keys.
- **Mutation check** [verified]: two review agents broke the code one line at a time in a scratch copy and recorded
  which test fails. Tests were then added or extended for every guard that no test caught. Final result: 130 of
  131 mutations caught. The one left is an approval expiry with no time zone, which still stops `run` with an
  error before any call.
- **Code changes:** `judge_panel.py build --set wording` now checks `--source-run-id` and `--unblind` before it loads
  the data, so its test runs without `data/`; `audit_dpo/sampling.py` lost three unused parts
  (`allow_short_reserve`, `Draw.skipped`, `Draw.role`).
- **Checks:** `make check` (114 tests: 73 ours, 41 Wen's), `make reproduce` (byte-identical), `make length` and
  `build_subsets.py --check` pass; without `data/` the suite passes with the 4 data tests skipped.

**2026-11-23 (style and names)**
- At Ivan's request, Claude Code agents shortened every docstring and comment in the team's code to one factual
  line, removed every `typing.Any` (Wen's `subsets.py` and `build_subsets.py` excepted) and added a `make lint` check
  for it; an AST comparison showed no logic change. The package was renamed `dpoaudit` → `audit_dpo` to match the
  project name. Claude fixed a raw-log crash on a lone UTF-16 surrogate in a reply (with a test). `make check`
  (115 tests), `make reproduce`, `make length` and `build_subsets.py --check` pass.

## 5. Facts for the impact statement

- **Data.** Public datasets only, at pinned revisions with SHA-256 checks: UltraFeedback-binarized (MIT) and the raw
  UltraFeedback files (MIT), Selective DPO's released orderings (Apache-2.0), and, for Experiment 1 and the
  2026-11-10 check, RewardBench 2 (ODC-BY) and HelpSteer3 (CC-BY-4.0). The licences are from the archived protocol
  (`runs/archive-docs-2026-11-22/protocol.md` §2.1). The only new human labels are the authors' own 100-pair audit
  (§2); there are no participants outside the team.
- **Privacy and keys.** API keys are read in-process at run time and are never printed, logged or written to
  files. Saved API responses were scanned for key leaks. Experiment 1's OpenRouter requests set
  `data_collection: "deny"` and turned provider fallbacks off.
- **Bias in the instruments.** The judges' position bias and length preference are measured, not assumed away. In
  Experiment 1 the judges picked the longer response in 64–71% of H20 verdicts, and in 40 of the 49 reversed pairs
  the UF-rejected answer was the longer one (details in `experiment_01_judge_panel/report.md`). This is why the plan
  has length controls (Rand-50, Len-50, Easy-Len-50) and why every judge figure is shown next to a "pick the longer
  answer" baseline.
- **Licences to respect on release.** The Llama 3.3 licence requires that models trained on Llama "outputs or
  results" and then distributed carry "Llama" at the start of their names. Check this before releasing any
  checkpoint trained on panel-flipped labels. Releasing verdicts and code is fine.
- **Compute.** As of 2026-11-23, the only spending is LLM-judge API calls: about $3.71 for Experiment 1
  (2026-10-04) and $0.87 for the 2026-11-10 known-answer check (`docs/protocol.md` §10). No GPU training has run.
  The planned budget (about 60 A100 hours and about $80 of judge calls) is in `docs/plan.md` §5.

## 6. Keeping this log current

Add a dated bullet whenever an AI tool produces something that ends up in the paper, the code or a decision. Say
what was produced, how it was checked, and what was changed as a result. Keep personal details out.
