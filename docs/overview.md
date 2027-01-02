# Overview

**Are Hard Examples Hard or Mislabeled? An Analysis of Discarded Pairs in Direct Preference Optimization**

Ivan Dobrovolskyi, Keshav Shivam and Wen Han Mei, for Stanford's CS329H, Machine Learning from Human Preferences
(Autumn 2026). This document gives the study's steps and their rules. A source in brackets marks where a rule comes
from: [TA] the course TA's advice on Ed, [Review] the team's review of the judge prompt, [Lx] CS329H lecture x. The
study's limits, its main differences from the methods it builds on and what was added after the results are listed
under [Differences and limits](#differences-and-limits); smaller differences are noted in their steps. The
deliverables are the paper and this code, with a contribution statement and three 150-word AI disclosures.

## Report

### Abstract

### 1 Introduction and Background

#### 1.1 Background

#### 1.2 Motivation and Problem Context

We ask the following research questions (Fig. 1):

**Q1:** How many of the dropped preference pairs in Selective DPO are mislabeled, how many are contested, and how many
are actually hard to learn?

**Q2:** Does fixing mislabeled pairs (Audit DPO, ours) result in a stronger model as compared to dropping them
(Selective DPO) or keeping them (Full DPO)?

**Q3:** How much of the difficulty ranking and the performance gain in Selective DPO comes from response length bias?

<!-- show: figure_overview.pdf -->

**Figure 1:** Study overview: UltraFeedback's most difficult 50% and easiest 20% are scored by 3 LLM judges from
different providers → A human audit checks flip precision and estimates reversal rate with Prediction-Powered Inference
→ 0.6B and 1.7B Qwen3 models are trained on 6 DPO datasets → Evaluation performed on AlpacaEval 2 and MT-Bench.

#### 1.3 Related Work

#### 1.4 Contributions

### 2 Methods

#### 2.1 Problem setup: DPO, Selective DPO and definition of difficulty

Following Selective DPO, we define the preference dataset $\mathcal{D} = \{(x_i, y_{w,i}, y_{l,i})\}_{i=1}^{N}$ from
UltraFeedback-binarized (`train_prefs`, [cui2024ultrafeedback, tunstall2024zephyr]), containing a prompt $x$, a
preferred response $y_w$, and a rejected response $y_l$ with a total of $N = 60{,}679$ pairs after pre-processing by
removing duplicate and identical response rows. Direct Preference Optimization (DPO; [rafailov2023direct]) aligns a
policy $\pi_\theta$ against a frozen supervised fine-tuning (SFT) reference model $\pi_{\mathrm{ref}}$ with an implicit
reward $\hat{r}_\theta$, a pairwise margin $m_\theta$, and Bradley–Terry logistic loss $\ell_\theta$:

$$
\begin{aligned}
\hat{r}_\theta(x, y) &= \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}, \qquad
m_\theta(x, y_w, y_l) = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l), \\
\ell_\theta(x, y_w, y_l) &= -\log \sigma\big(m_\theta(x, y_w, y_l)\big), \\
\nabla_\theta \ell_\theta(x, y_w, y_l) &= -\beta\, \sigma\big(-m_\theta(x, y_w, y_l)\big)
\Big[\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\Big],
\end{aligned}
\tag{1}
$$

where we choose the hyperparameter $\beta = 0.01$ for KL regularization strength, identical to Selective DPO, with
sigmoid $\sigma(u) = (1 + e^{-u})^{-1}$. The gradient weight $\sigma(-m_\theta)$ is highest when the policy strongly
disagrees with the pair's label, so a mislabeled pair receives the largest gradient value and forces the policy in the
wrong direction [rafailov2023direct] [chowdhury2024provablyrobustdpoaligning]. Selective DPO [gao2025principled] uses
validation loss as a proxy for a learned step and defines difficulty by taking 3 random half-splits of $\mathcal{D}$
(one per seed) and averaging each pair's held-out DPO loss $\ell_i^{(s,c)}$ across the 3 seeds and, in their released
ordering, 4 checkpoints trained on the opposite fold:

$$
d_i = \frac{1}{12} \sum_{s=1}^{3} \sum_{c=1}^{4} \ell_i^{(s,c)}. \tag{2}
$$

We borrow Selective DPO's released Qwen2.5-7B scores $d_i$ for our experiments. We also verify how they differ from our
own Qwen3 losses in Appendix B.2. Let $r_i \in \{1, \dots, N\}$ denote the rank of $d_i$, and subsequently define our
three slices:

$$
\mathrm{E50} = \{\, i \in \mathcal{D} : r_i \le \lceil 0.5N \rceil \,\}, \qquad
\mathrm{H50} = \mathcal{D} \setminus \mathrm{E50}, \qquad
\mathrm{E20} = \{\, i \in \mathcal{D} : r_i \le \lfloor 0.2N \rfloor \,\}. \tag{3}
$$

Table 1 lists exact pair counts.

#### 2.2 Judge Panel

We define dataset $\mathcal{D}_{\text{audit}} = \mathrm{H50} \cup \mathrm{E20}$ with 42,474 pairs to compare reversal
rates in H50 against the E20 slice, and then evaluate $\mathcal{D}_{\text{audit}}$ with a panel of 3 AI judges
$\mathcal{J} = \{\text{Claude Haiku 5.5}, \text{Gemini 3.1 Flash-Lite}, \text{Llama 3.3 70B}\}$, and 2 answer orders
$\mathcal{O} = \{(y_w, y_l), (y_l, y_w)\}$ (prompt in Appendix A), giving:

$$
N_{\text{judgments}} = |\mathcal{D}_{\text{audit}}| \cdot |\mathcal{J}| \cdot |\mathcal{O}| = 254{,}844. \tag{4}
$$

We deliberately exclude OpenAI because GPT-4 wrote UltraFeedback's labels, and Qwen models to avoid using the same
family as the Selective DPO Qwen model selector and our trained Qwen3 models (though Llama and Gemini still grade their
own families among UltraFeedback's generators).

For each pair $i \in \mathcal{D}_{\text{audit}}$ and frame $(j, o) \in \mathcal{J} \times \mathcal{O}$, let
$v_{i,j,o} \in \{R, C, \emptyset\}$ denote a verdict preferring $y_{l,i}$, or preferring $y_{w,i}$, or Missing
(non-A/B output or API call refusal). Then define counts of verdicts $n_{R,i} = |\{(j, o) : v_{i,j,o} = R\}|$ and
$n_{C,i} = |\{(j, o) : v_{i,j,o} = C\}|$. Applying the unambiguous-choice principle [bernheim2009beyond], each of the
frames acts as a veto:

$$
\operatorname{class}(i) =
\begin{cases}
\text{Reversed} & n_{R,i} = 6, \\
\text{Confirmed} & n_{C,i} = 6, \\
\text{Missing} & n_{R,i} + n_{C,i} < 6, \\
\text{Contested} & \text{otherwise.}
\end{cases}
\tag{5}
$$

In Audit DPO, we flip labels only on H50 Reversed pairs and keep the original labels for the remaining pairs; then a
blind human review checks these flips in Section 2.3. We treat Missing pairs as Contested (54.4% + 1.2% = 55.6%).

**Table 1:** Training dataset composition and H50 judge-panel breakdown across all DPO methods.

<!-- show: table-one -->

#### 2.3 Author audit, Active PPI and reliability

To run a blind human audit, the three authors each label 100 H50 pairs on our own, in a randomized A/B order. We set
$Y_i = 1$ when at least two authors prefer $y_{l,i}$, and 0 otherwise. We split these 100 pairs into two 50-pair halves:
Part 1 is a uniform sample from the 4,213 reversed pairs, and Part 2 is picked from the rest of H50 with
uncertainty-weighted active sampling (details in Appendix A.2). On Part 1, we count the flips as label errors only if
the 95% Wilson lower bound on our majority agreement is above 0.5. We also compare our agreement with a simple rule that
always picks the longer answer.

To estimate $\theta$, the share of $N = |\mathrm{H50}| = 30{,}339$ pairs where the author majority prefers $y_{l,i}$, we
use Active Prediction-Powered Inference (Active PPI) [zrnic2024active]:

$$
\hat{\theta}_{\pi,\lambda} = \frac{1}{N} \sum_{i=1}^{N} \Big[\lambda f(X_i) + \big(Y_i - \lambda f(X_i)\big)
\frac{\xi_i}{\pi(X_i)}\Big], \qquad \xi_i \sim \operatorname{Bernoulli}\big(\pi(X_i)\big), \tag{6}
$$

where $f(X_i) = f_i$ is the share of valid panel verdicts preferring $y_{l,i}$, $\xi_i = 1$ if pair $i$ is audited,
$\pi(X_i)$ is its combined inclusion probability over both parts (Appendix A.2), and $\lambda$ weights the judge
predictions ($\lambda = 1$ for Active PPI, $\lambda = \lambda^*$ for PPI++ [angelopoulos2023ppi++], and $\lambda = 0$
for the audit-alone estimator), with 95% Wald intervals
$\hat{\theta}_{\pi,\lambda} \pm 1.96 \sqrt{\widehat{\operatorname{Var}}(\hat{\theta}_{\pi,\lambda})}$.

Finally, we report Krippendorff's nominal $\alpha = 1 - D_o / D_e$ [krippendorff2004content], Fleiss' $\kappa$
[fleiss1971measuring] and Gwet's AC$_1$ [gwet2008computing], with 2,000-resample pair-bootstrap 95% CIs on the 100
audit pairs.

#### 2.4 Controlling for Completion Length

To understand how much of Selective DPO's difficulty ranking and gains are due to preferring longer responses, we
construct three datasets (Table 1): Rand-50, Len-50, and Easy-Len-50. Rand-50 is a random half of the training dataset.
Len-50 matches the length distribution of the dataset produced by Selective DPO by matching its count in each cell of
length decile, which answer is longer, and chat/task type, sampling randomly within each cell. Easy-Len-50 sorts
preference pairs into 10 equal-count buckets $D_1, D_2, \dots, D_{10}$ by total-length decile (sum of character counts
of $y_w$ and $y_l$), ranks the pairs in each $D_i$ by Selective DPO's existing scores, and then selects the easiest half
of each $D_i$.

<!-- show: length_subsets.json -->

#### 2.5 Training and Evaluation

We train our ladder of 2 models, Qwen3-0.6B-Base and Qwen3-1.7B-Base [yang2025qwen3], on one shared SFT checkpoint per
size and then run DPO (Eq. 1) on each of the six training sets in Table 1. In Audit DPO, we swap $(y_{w,i}, y_{l,i})$
on flipped pairs. See Table 3 (Appendix B) for full training settings. In total, we train 14 models: one SFT checkpoint
plus six DPO runs per model size.

We then evaluate all 14 models on AlpacaEval 2 [alpaca_eval] and MT-Bench [zheng2023judging], using GPT-4o as the
primary judge and DeepSeek V3.1 as the secondary judge. We decode with top-$p = 1$ (seeded per batch of 16 prompts) at
temperature 0.7 and up to 2,048 new tokens on AlpacaEval 2, and FastChat's per-category temperatures (0.7 for
writing/roleplay, 0.1 for STEM/humanities, greedy otherwise) up to 1,024 new tokens on MT-Bench. On AlpacaEval 2, we
report length-controlled win rate (LC) [dubois2024lengthcontrolled]:

$$
\mathrm{LC} = \frac{100}{n} \sum_{i=1}^{n} \hat{p}_i \Big|_{\Delta L_i = 0}, \tag{7}
$$

where $\hat{p}_i$ is the judge's probability that the reply beats GPT-4 Turbo's from AlpacaEval's length-controlled fit
with $\Delta L_i = 0$. GPT-4o's content filter refused 2 AlpacaEval prompts per run (3 in 0.6B Rand-50 DPO), which are
excluded from that run's win rate; DeepSeek refused none. On MT-Bench, we report overall mean scores (1–10).

We focus on four comparisons: Audit vs. Full, Audit vs. Selective, Len-50 vs. Selective, and Easy-Len-50 vs.
Selective. For each, we take 2,000 bootstrap resamples of the prompts, to get 95% intervals.

#### 2.6 Implementation Details

### 3 Results and Discussion

#### 3.1 Auditing the discarded pairs

An LLM judge panel's audit of pairs in the bottom 20th percentile (E20) and top 50th percentile (H50) in the
UltraFeedback dataset (difficulty measured by Selective DPO's held-out validation loss) demonstrated a split in
agreement as difficulty increases (Fig. 2). Overall, 16,514 out of 30,339 preference pairs in H50 were contested, 4,213
reversed, and 9,251 confirmed (Table 1). On E20, the panel has mostly unanimous agreement, but on H50, the
confirmations steadily drop from 55% at the 50th percentile to < 5% at the 99th. Most pairs are contested rather than
mislabeled, except at the top of the loss curve where the reversals are concentrated.

<!-- show: figure_difficulty_map.pdf -->

**Figure 2:** LLM judge audit of UltraFeedback vs. the hardness percentile, with hardness quantified by the Selective
DPO loss (held-out validation loss). We use Claude Haiku 5.5, Gemini 3.1 Flash-Lite, and Llama 3.3 70B as judges, and
each pair is evaluated twice with the order swapped to mitigate ordering bias.

<!-- show: panel_difficulty_bins.csv -->
<!-- show: panel_summary.json -->

To verify that the unanimous panel reversal reflects true label errors, the authors ran a blind human audit ($n = 3$)
on 100 H50 pairs. Of these, the authors agreed with reversals 76% of the time, well above chance, whereas simply
picking the longest response agreed only 48% of the time (Fig. 3a). Using these human labelled pairs, we estimated the
reversal rate across H50 using Prediction Powered Inference (PPI), and found that Active PPI estimates that the author
majority would have reversed 42.3% of pairs (PPI++ 41.9%, audit alone 38.6%). The inter-rater reliability amongst the
three authors on H50 is low, with Fleiss $\kappa$, Krippendorff $\alpha$ and Gwet's AC$_1$ all around 0.17-0.20,
highlighting the subjective nature of rating the most difficult preference pairs (Fig. 3b). Agreement moderately rises
between the authors and the judges to around 0.35 - 0.50. The LLM judges inter-agreement on E20 appears deceptively
lower than H50 (0.3 vs 0.5) despite the near-total consensus on E20 due to the prevalence paradox (where $\kappa$ and
$\alpha$ inflate estimates of chance agreement), but Gwet's AC$_1$ corrects for this and is at 0.9.

<!-- show: figure_audit.pdf -->

**Figure 3:** Human audit of 100 UltraFeedback pairs - 50 reversed pairs and 50 sampled from H50. **(a)** Precision of
the LLM panel's flips (top) as compared to the authors' rating and the length. Estimates of the rate of the most
difficult half of data (bottom) that the author majority would flip using Prediction Powered Inference (PPI). **(b)**
Annotator agreement between authors and LLM judge subsets, measured by chance corrected coefficients.

<!-- show: panel_audit.json -->
<!-- show: panel_reliability.json -->

#### 3.2 Audit DPO Performance

<!-- show: figure_eval.pdf -->

**Figure 4:** Qwen3 0.6B and 1.7B model evaluation results on AlpacaEval 2 and MT-Bench (with GPT-4o and DeepSeek
raters) as compared to Full DPO.

We trained a single SFT checkpoint and six DPO models for both Qwen3 0.6B and 1.7B models, and evaluated them on
AlpacaEval 2 and MT-Bench using GPT-4o and DeepSeek judges (Fig. 4). Notably, at 1.7B, the GPT-4o and DeepSeek raters
had consistent rankings.

Relabelling the unanimously reversed pairs in Audit DPO helps as compared to Full DPO, most notably on AlpacaEval 2 by
+2.4 (GPT-4o) and +1.9 (DeepSeek) LC win rate on 1.7B. However, Selective DPO almost uniformly outperformed Audit DPO,
revealing that keeping contested pairs even after auditing may dilute the gradients more than simply dropping the
hardest half of the dataset.

<!-- show: differences question=Q2 -->

Selective DPO trains six models on half the dataset to find the most difficult half of the data to drop, requiring 3x
the training FLOPs as Full DPO (6 runs x 0.5 dataset size). This is too expensive at frontier model size scales, not to
mention it wastes valuable vendor data. On the other hand, standalone Audit DPO could avoid this overhead by replacing
the six-model pipeline with inference-only judging forward passes, which can be amortized across training runs and
eliminate this FLOPs increase.

#### 3.3 Effects of Response Length

Finally, our length controlled experiments decouple verbosity bias from truly difficult data in Selective DPO. Fig. 5a
reveals a U-shaped curve comparing response length and hardness percentile, with a skew for shorter responses falling
in the upper discarded half. Matching this length distribution with random sampling across length deciles (Len-50)
performs worse than Selective and Full DPO (Fig 4). However, selecting the easiest 50% within each decile (Easy-Len-50)
matches Selective DPO (Fig. 4, Fig. 5b). Therefore, difficulty filtering, not length bias, appears to drive Selective
DPO's gains.

<!-- show: figure_length.pdf -->

**Figure 5:** **(a)** The sum of the answers lengths vs. Selective DPO's hardness percentile. Note the U shaped curve
with a slight skew for shorter answers falling in H50. **(b)** Len-50 and Easy-Len-50 dataset evaluation results as
compared to Selective DPO on AlpacaEval 2.

<!-- show: differences question=Q3 -->
<!-- show: length_difficulty.json -->

#### 3.4 Limitations

### 4 Conclusion and Future Work

### Appendix

#### A Judge panel and Human audit

##### A.1 Judge panel

<!-- show: panel-prompt -->

##### A.2 Human audit sampling

Part 2 is drawn from the remaining H50 pairs using the active sampling rule

$$
\pi_A(x) \propto \sqrt{\mathbb{E}\big[(Y - f(X))^2 \mid X = x\big]}, \tag{8}
$$

with sampling weight $0.8 + 0.2\, u_i / \bar{u}$, where $u_i = \sqrt{f_i (1 - f_i)}$, $\bar{u}$ is the mean over H50,
and $f(X_i) = f_i$ is the share of valid panel verdicts preferring $y_{l,i}$. The combined inclusion probability over
both parts is

$$
\pi(X_i) = 1 - (1 - \pi_{F,i})(1 - \pi_{A,i}), \tag{9}
$$

where $\pi_{F,i} = 50/4{,}213$ for Reversed pairs and 0 otherwise.

#### B Training

##### B.1 Training settings

##### B.2 Difficulty-ranking agreement

In Fig. 6 we compare the 2-fold out-of-fold DPO loss rankings of our Qwen3-0.6B and Qwen3-1.7B models against
Selective DPO's Qwen2.5-7B ranking. We conclude that our model sizes stay relatively close to the reference ranking with
$\rho = 0.75$ and agree on 78%–79% of the H50 split.

<!-- show: figure_rank_agreement.pdf -->

**Figure 6:** Two-fold difficulty-ranking agreement from our own training runs against Selective DPO Qwen2.5-7B. The
curves show medians, and the shaded bands show the interquartile range.

<!-- show: analysis_agreement.json -->
<!-- show: analysis_rank_bins.csv -->

## Research questions

- **Q1:** How many of the dropped pairs are mislabeled, how many are contested between different preferences, and how
  many are actually difficult?
- **Q2:** Does fixing the mislabeled pairs give a better model than dropping them (Selective DPO) or keeping them
  (Full DPO)?
- **Q3:** How much of the ranking, and of the gain, comes from response length?

## The study in the course

| Part of the study | CS329H |
|---|---|
| Why a wrong label on a difficult pair hurts most | Textbook §1.2: DPO applies a Bradley–Terry model to the implicit reward, and its gradient on a pair grows with how wrongly the model ranks it; L8: "Direct Preference Optimization: get rid of RL", substituting into Bradley–Terry |
| Selecting pairs by difficulty | Textbook §2.17: comparisons close to 50/50 carry the most information, and a selector with bad parameter estimates picks the wrong items |
| Three LLM judges re-label the difficult pairs, with a rubric-free prompt, checked by an author audit | L8: RLAIF "replaces the human click with a prompted judge"; its side effects include "Rubric literalism"; "Humans label a small audit set to check agreement with the judge" |
| Both answer orders and a length baseline | L14: judge biases, "Position, Verbosity, Self-preference" |
| A label flips only when every judge, in both orders, agrees | L14, robustness: "act only where all frames agree"; L16: aggregating votes |
| Contested pairs keep their label | L9: pluralistic alignment; L16: "DPO with Heterogeneous Users" |
| Agreement by Fleiss' κ, Krippendorff's α and Gwet's AC1 | L14, reliability: "do f, f′ measure one thing?" |
| The author audit estimates the reversal rate with active PPI | L14: prediction-powered inference, "Active PPI" |
| Length-matched training sets and the length-controlled win rate | L14, partialling out: "remove what we don't count" |

Textbook: Truong, Haupt and Koyejo, *Machine Learning from Human Preferences* (`truong2025machine`). Lectures: L8
Alignment in Practice, L9 Personalization, L14 Inversion, L16 Social Choice.

## Data

- **Selective DPO** (`gao2025principled`) scores each UltraFeedback (UF) pair by its held-out DPO validation loss and
  drops the most difficult τ = 50%, as pairs that hinder alignment "by exceeding the model's capacity" [verified]. The
  loss is computed against the label, so it also rises when the label is wrong, a tie or a close call.
- **Inputs:** UltraFeedback-binarized `train_prefs` and Selective DPO's released Qwen2.5-7B `learning_order`, at the
  revisions pinned in `audit_dpo/config.py`. The panel and every training set use this ordering, so the selection needs
  no scoring models; step 8 checks it against the held-out losses of the 2-fold check (step 6).
- **Pairs:** 61,135 rows; the 22 rows of 11 duplicated prompt_ids are dropped, and the join with the ordering gives
  **N = 60,679** [verified]. Pairs are sorted by (learning_order, prompt_id); higher is more difficult.
- **H50** is the most difficult 30,339 pairs: the half Selective DPO drops, and the only pairs whose labels can change.
  It has 25,288 non-tie pairs and 5,051 score ties [verified].
- **E20** is the easiest 12,135 pairs, Q1's comparison: 11,364 non-tie pairs and 771 score ties [verified].
- **Score ties** (16.6% of H50 [verified]): GPT-4 gave both answers the same score, so UF-binarized set the direction
  arbitrarily, and DPO trains on it anyway. Ties are judged and classified like every other pair.
- **The UF label** is GPT-4's per-response critique score. It goes against GPT-4's own aspect ratings in 4.9% of the
  non-tie E20 pairs and in 37.6% of the non-tie pairs in the most difficult 20% [verified: recomputed from the pinned
  UltraFeedback files; no script in the repo]. 10 of UF's 17 generators are Llama-based and one (Bard) is Google's
  [verified], so the Llama and Gemini judges sometimes grade their own family.
- **Samples** are drawn by hash rank on the public seed in `audit_dpo/config.py`. The audit's ids and A/B orders are
  random instead, so nobody can recompute them from the seed.

## 1. Judge panel

All of H50 and E20, **42,474 pairs**, go to three judges in both answer orders: 254,844 jobs, 255,845 call attempts with retries [verified]
(`audit_dpo/panel/judge.py`).

| Judge | Model | Endpoint | Price per M tokens (in / out), at the run |
|---|---|---|---|
| Claude | `anthropic/claude-haiku-5.5` (20261007) | amazon-bedrock | $0.10 / $0.50 |
| Gemini | `google/gemini-3.1-flash-lite` (20260507) | google-vertex/global | $0.25 / $1.50 |
| Llama | `meta-llama/llama-3.3-70b-instruct` | akashml/fp8 | $0.20 / $0.52 |

The prompt (`audit_dpo/panel/config.py`), sent as the only message:

```text
<instruction>
{{INSTRUCTION}}
</instruction>

<response_A>
{{RESPONSE_A}}
</response_A>

<response_B>
{{RESPONSE_B}}
</response_B>

Which response better answers the instruction? You must pick one, even if both are flawed.
Reply with only the letter A or B.
```

- **Three judges, one per provider**, through OpenRouter, each on one pinned zero-data-retention endpoint
  with no fallbacks. OpenAI models are not judges (GPT-4 wrote the UF labels), and neither are Qwen models (the
  selector and the trained models' family).
- **Decoding:** Gemini and Llama run at temperature 0 with a fixed seed. Claude's endpoint takes no temperature or seed,
  so none is sent. Gemini's thinking cannot be turned off, so it runs at "minimal" with 256 output tokens; the others
  get 16. Llama runs at fp8, because the one 16-bit endpoint costs over three times as much (`panel/config.py`).
- **Rubric-free:** the prompt only asks which response better answers the instruction. One user
  message, no system message and no criteria; no scores, model names, ids or dataset names.
- **Forced choice** [TA]: one letter, no reasoning, no tie or abstain option. Without the "must pick one" line, Gemini
  answered A or B 94 times in 100 on a test of 50 middle-ranked pairs in both orders (none from H50 or E20); with it,
  100 in 100, as did Claude and Llama [agent-reported: prompt test of 2026-11-24; answers not kept]. A verdict is A or
  B when the stripped answer is exactly A, B, A. or B.; anything else is a missing verdict (`score.verdict_from_text`).
- **Both orders** [TA]: every pair goes once with UF-chosen in slot A and once in slot B. A judge whose two verdicts
  differ followed the position, so each judge's order consistency is its position-bias check.
- **The prompt is fixed** once the run starts.
- **Every attempt is logged** as one line in `runs/panel/<judge>.jsonl`, with the answer text, the served model, the
  cost and the status. A job is one pair in one order; it is done when its last line is `ok` or `rejected`, and a rerun
  sends every job not done.

  | Status | When | Then |
  |---|---|---|
  | `ok` | HTTP 200 from the pinned model | done; the verdict is read from the text |
  | `rejected` | HTTP 400, 413 or 422, or a 403 saying the prompt was blocked | done; a missing verdict |
  | `error` | 408, 429, 5xx, a timeout, or a 200 that is not JSON or holds an error | retried, then sent again next run |

  Any other reply stops the run with one line and is not logged: HTTP 401, 402, any other 403 (a key or budget limit)
  or 404, any other status, a 200 with a field of the wrong type, or a served model or provider that is not the pinned
  one. The shared code also counts a content-filter refusal (OpenRouter's `content_policy_violation` or `refusal`
  403) as `rejected`; during the panel run such a refusal stopped the run instead.
- **Published:** every answer is one public table, `panel.parquet` on `auditdpo/panel`, pinned in `audit_dpo/config.py`.
  `panel/publish.py` uploads it with the pair table `pairs.parquet` and, once the labels are in, the audit table
  `audit.parquet`. The authors do not open it while labelling.
- **Cost:** $38.87. The code has no budget: the OpenRouter key's
  credit limit is the cap.
- **Complete** when every job is done; the audit draw and scoring need a complete run. `panel/judge.py` prints no
  verdict.

## 2. Audit draw

`panel/audit.py` draws 100 pairs from H50 as soon as the panel run is complete and before anyone sees a panel result.
All three authors label all of them, so Fleiss' κ can be computed.

- **Part F, the flip check** [Review]: 50 pairs drawn uniformly by hash rank from the R H50 pairs the panel reverses
  (step 4), or all of them if R < 50. A reversed H50 pair's inclusion probability is π_F,i = min(50, R) / R; any other
  pair's is 0.
- **Part A, the active sample** [L14]: n_A = 100 − min(50, R) pairs from the rest of H50 by sequential Poisson sampling
  on the hash, so pairs the judges split on are drawn more often:
  - f_i is the share of pair i's valid panel verdicts that prefer UF-rejected (0.5 if none is valid);
  - s_i = √(f_i (1 − f_i));
  - its size is λ_i = 0.8 + 0.2 · s_i / mean(s), the mean taken over H50;
  - u_i is the pair's hash read as a uniform number in [0, 1);
  - the n_A pairs with the smallest u_i / λ_i are taken.

  Then π_A,i ≈ min(1, n_A λ_i / Σλ), summing over H50 outside Part F. The floor of 0.8 was set by simulation on a
  synthetic H50 before the panel run: its intervals cover 92–99% there (`tests/test_active_ppi.py`).
- **Combined inclusion probability:** π_i = 1 − (1 − π_F,i)(1 − π_A,i).
- **Label files:** `annotations/rater1.csv`, `rater2.csv` and `rater3.csv` hold the same rows (`id`, `instruction`,
  `response_A`, `response_B` and an empty `label`), under random ids and with one random A/B order per pair.
  `annotations/audit_draw.csv` maps each id to its pair, part, π, f, tie flag and order.
- `audit.py` prints no panel result, and it refuses to run if the label files already have rows, so it never overwrites
  the authors' work.

## 3. Labelling

- **The judges' question** [TA: "use the same prompt for both the LLM judges and the human annotators"]: "Which
  response better answers the instruction?" A or B in every row, with no tie and no skip.
- **Blind** [TA: label "before you see any judge results so it's actually blind"]: until all three files are back,
  nobody opens the panel answers, `annotations/audit_draw.csv` or another author's file.
- **Alone and without AI tools.** No crowdworkers.
- `make panel-rater` opens the labelling page.

## 4. Scoring

`panel/score.py` stops with one line while any label is empty, and then writes `results/panel_*.json` and
`results/panel_difficulty_bins.csv`.

**Verdicts.** Each pair has 6 verdicts (3 judges × 2 orders), each coded by the UF answer it prefers, so the slot drops
out. A missing verdict is an answer other than A or B, or a rejected request.

| Class | Rule | Q1 reading in H50 | Audit DPO's training data |
|---|---|---|---|
| Reversed | all 6 prefer UF-rejected | panel-reversed | label flipped (H50 only) |
| Confirmed | all 6 prefer UF-chosen | actually difficult: the panel backs the label | kept |
| Contested | no missing verdict, not unanimous | contested | kept |
| Missing | any verdict missing | contested (not unanimous); also counted on its own | kept |

**The flip list:**
- A label flips only when all 6 verdicts prefer UF-rejected. There are no 2-of-3 flips, and the rule is never relaxed
  after seeing the data.
- Only H50 Reversed pairs are flipped. E20 reversals are counted, never flipped.
- Reversed ties are flipped like any other pair, since the flip rule has no tie exception (`config.FLIP_TIES`), and are
  also listed on their own. In the audit, the author majority backs 15 of the 18 ties in Part F.
- The `flip` column of `pairs.parquet` is Audit DPO's flip list.
- **Why unanimity** [L14, `bernheim2009beyond`; L16]: each judge in each order is a frame, and the label moves only if
  every frame says so ("Frames don't get averaged — they get a veto."). One biased judge can block a flip but cannot
  cause one. A bias all three share, length above all, still gets through, and the author audit is the check on it.

**Q1:**
- Per slice (H50 and E20), the count and share of each class with Wilson 95% intervals: over all pairs (the headline,
  because Q1 asks about every pair Selective DPO drops, ties included), over non-tie pairs and over ties.
- Q1's three-way split puts Missing with Contested. Missing pairs also give a bound: the Reversed share if every
  Missing pair whose valid verdicts all prefer UF-rejected were Reversed.
- The difference in reversal rate, H50 − E20, with a Newcombe interval, for all pairs and for non-tie pairs, with the
  same bound.
- **Length baseline** [Review]: the share of Reversed pairs where UF-rejected is the longer answer, next to its base
  rate, 47.7% of H50 non-tie pairs of unequal length [verified]. Every judge figure is shown next to the "pick the
  longer answer" rule.
- Missing verdicts per judge and slice.

**Agreement** [TA: "use a lot of different metrics"]:
- Raw agreement is inflated: two raters who each say "A" 80% of the time, whatever the content, agree
  0.8² + 0.2² = 68% of the time [L14]. A chance-corrected measure always goes next to it.
- **Fleiss' κ** (`fleiss1971measuring`), **Krippendorff's α**, nominal (`krippendorff2004content`), and **Gwet's AC1**
  (`gwet2008computing`). α is the TA's; it handles missing verdicts, and the bar is "α ≥ 0.80 to rely on the data,
  α ≥ 0.667 for tentative conclusions" [L14]. AC1 is often the better choice for nominal labels with three or more
  raters (CS 321M Lecture 7, p. 54), because κ over-corrects when one label dominates (the prevalence paradox, p. 56),
  as expected in E20.
- **Among the judges:** each judge's order consistency, pairwise
  agreement, and κ, α and AC1 across the three judges.
- **Among the authors and with the judges**, each with a pair-level bootstrap 95% interval (2,000 resamples, fixed
  seed): κ, α and AC1 across the three authors; across the authors and the three judges, a judge counting only where its
  two orders agree; and across the authors and the six judge × order runs. Also Cohen's κ and raw agreement of the
  author majority with each judge, and agreement with the panel in Part F and Part A, next to the "pick the longer"
  rule. Fleiss' κ uses only the units every rater labels; α and AC1 use every unit with two or more values. With a
  judge counted only where its orders agree, κ rests on 69 of the 100 audit pairs (19 of Part A's 50) [verified,
  `panel_reliability.json`].
- **Within each part** [Review; added after the results]: the same three groups within Part F and within Part A (`panel_reliability.json`, `audit`). Part
  F was drawn as six of six reversed, so its κ is near 0 by prevalence; AC1 and raw agreement are the readable figures
  there.

**Active PPI** [L14; `angelopoulos2023ppi++`; `zrnic2024active`]:
- Y_i = 1 if the author majority prefers UF-rejected, else 0.
- **Target θ:** the share of H50 pairs whose author-majority label prefers UF-rejected. The headline covers all H50
  pairs (N = 30,339); a secondary estimate covers the non-tie H50 pairs (N = 25,288), with every mean and sum over them
  only.
- **Estimator:** θ̂(l) = l · mean_H50(f) + (1/N) · Σ over labelled i of (Y_i − l f_i) / π_i, at l = 1 (PPI, the
  headline), l = 0 (humans only) and l* = Σ w_i f_i Y_i / Σ w_i f_i² with w_i = (1 − π_i) / π_i² (PPI++, the l that
  minimises the estimated variance).
- **Variance:** V̂(l) = (1/N²) · Σ over labelled i of (1 − π_i) (Y_i − l f_i)² / π_i², and the 95% interval is
  θ̂(l) ± 1.96 √V̂(l).
- **Uniform comparison:** the interval width a uniform random sample of the same size would have given, estimated from
  the labelled pairs.
- **How it came out:** the active design's interval is wider than a uniform 100-pair sample's: 0.225 against 0.178 at
  l = 1, and 0.224 against 0.176 at l* [verified, `panel_audit.json`]. Part F spends 50 of the 100 labels on the 14% of
  H50 the panel reverses, and Part A's 50 pairs carry 98% of the variance at l = 1 [verified: recomputed from
  `audit.parquet`].

**Precision of the flips** [TA: "when the jury unanimously says a label is wrong, how often do humans agree?"]:
- The share of Part F where the author majority prefers UF-rejected, with a Wilson 95% interval, next to the "pick the
  longer" rule on the same pairs and the share of them where UF-rejected is longer.
- A flipped pair is called *mislabeled* only if the lower end of that interval is above 0.5; with 50 pairs that takes
  at least 32 agreements, and 35 of 50 gives 56–81% [verified]. Otherwise it is *panel-reversed*. The interval is
  reported either way.

## 5. Length controls

`audit_dpo/length/` measures how Selective DPO's difficulty follows answer length, the ranking half of Q3. It does so
for all four of Selective DPO's released orderings (Qwen2.5-7B, Gemma, Llama and Mistral), and it also
sets length against GPT-4's score gap and HelpSteer3's human preference strength (`wang2025helpsteer3`). Lengths are counted in characters, and a pair's length is both answers together. It also
builds four training sets of 30,340 pairs each:

| Set | Rule |
|---|---|
| Easy-50 | Selective DPO's kept half |
| Rand-50 | a random half |
| Len-50 | a random half with Easy-50's count in each cell of length group × which answer is longer × chat or task |
| Easy-Len-50 | the easiest half of each of 10 equal-count total-length groups (deciles), by Selective DPO's scores |

Task prompts are the ones from FLAN and FalseQA, and every other prompt counts as chat. The table of sets, one row per
pair with a 0/1 column per set, is published as `auditdpo/length` and pinned in `audit_dpo/config.py`.

Easy-Len-50 shares 26,951 of its 30,340 pairs with Easy-50 [verified, `analysis_composition.csv`]: its definition
ranks by the same scores within length groups, so the two sets differ in only 3,389 pairs.

## 6. Training

Six methods share the trainer, the hyperparameters, the seed and the evaluation; only the training data changes.

| Method | Training data | Role |
|---|---|---|
| Full DPO | all 60,679 pairs, UF labels | control |
| Selective DPO | Easy-50 | control |
| Audit DPO | all pairs, with the `flip` pairs' labels swapped | ours |
| Rand-50 DPO | Rand-50 | control |
| Len-50 DPO | Len-50 | ours |
| Easy-Len-50 DPO | Easy-Len-50 | ours |

- **Models:** Qwen3-0.6B-Base and Qwen3-1.7B-Base, each first fine-tuned for one epoch on
  `HuggingFaceH4/ultrachat_200k` (SFT, published as `auditdpo/qwen3-<size>-sft`), then trained with DPO for one epoch on
  each method's set, at seed 42: 12 DPO models.
- **Trainer:** Hugging Face TRL 0.24.0, `SFTTrainer` and a `DPOTrainer` subclass that logs every pair's DPO loss. The
  0.6B SFT ran on an NVIDIA L4, the 0.6B DPO runs and 2-fold check on an A100-SXM4-80GB, the 1.7B SFT on an H100 NVL,
  and the 1.7B DPO runs and 2-fold check on an H100 PCIe [verified: the published `run/manifest.json` files; the 2-fold
  checks' in the SFT repos' `run/hardness_2fold/`].
- **SFT:** the 207,865 `train_sft` conversations at `8049631`, learning rate 2e-5, cosine schedule, warmup 0.05,
  effective batch 64, packed into 1,024-token sequences, loss on the assistant turns only, bf16 weights; validation on
  2,000 `test_sft` conversations [verified: `train/gpu/config.py`, `sft.py` and the SFT manifests].
- **DPO hyperparameters:** Selective DPO's own recipe for Qwen2.5-7B
  (`selective-dpo/recipes/qwen-2.5-7b-uf-ob1.0-seed42.yaml` at `52653aa`): β 0.01, learning rate 8e-7, batch 128,
  cosine schedule, warmup 0.1, 1 epoch, max length 1,024 and prompt 512 under TRL 0.24.0's `keep_end` (see the
  differences and limits), for every method and both sizes. AdamW (theirs is `paged_adamw_32bit`, the same update).
- **Reference log-probs** are computed once per size, in Full DPO's run, and reused: every method's per-pair reference
  log-probs, and the 2-fold check's, equal Full DPO's, with Audit DPO's swapped on its 4,213 flipped pairs, and every
  DPO model's manifest names the pinned SFT revision [verified: `run/pair_losses_train.parquet` and `run/manifest.json`
  at the pinned revisions, `pair_losses_heldout.parquet` in `auditdpo/eval`].
- **Validation:** 2,000 pairs of UltraFeedback-binarized `test_prefs`, none of whose prompts is in training, scored
  every 100 steps. The curves and logs are in each model repo's `run/` folder (`val_metrics.json`, `train_log.jsonl`).
- **Determinism:** GPU runs are seeded, with deterministic algorithms in warn-only mode and TF32 matmuls allowed
  (`train/gpu/common.py`), so a rerun need not be bit-exact; no rerun measured the spread.
- **The 2-fold difficulty check:** Selective DPO's own measure of difficulty, run on our SFT model. The pairs are split
  in two, a DPO model is trained on each half, and each pair's loss is taken from the model that did not see it.

### Added after the first results: Confirmed DPO and Confirmed+Flipped DPO

Two methods add difficult pairs back to Selective DPO's easy half, one panel class at a time. They were added after the
12 DPO runs were evaluated, answer none of Q1–Q3 and are post-hoc pilots: one size (Qwen3-0.6B follows in Next steps 2),
one seed, one judge (from 2026-12-29 also a second judge, which decides nothing, and GPT-6 Luna: step 7, Judges).
Confirmed DPO asks a question a course TA raised after reading the paper: whether the difficult pairs all three judges
back still hurt training.

| Method | Training data | Pairs | Optimizer steps |
|---|---|---|---|
| Selective DPO | Easy-50 | 30,340 | 238 |
| Confirmed DPO | Easy-50 and the 9,251 Confirmed H50 pairs | 39,591 | 310 |
| Confirmed+Flipped DPO | those and the 4,213 Reversed H50 pairs, swapped as in Audit DPO | 43,804 | 343 |
| Audit DPO | every pair, the Reversed H50 pairs swapped | 60,679 | 475 |

The pairs are from `results/analysis_composition.csv`; one epoch at batch 128 takes ⌈pairs / 128⌉ steps, as Selective
DPO's 238 [verified: its `run/train_log.jsonl` at `79f8209`].

- **Why:** Selective DPO reads the difficult pairs as ones that hinder alignment "by exceeding the model's capacity"
  [verified]. If so, adding back even the Confirmed ones, which every judge backs in both orders, can hurt.
  Confirmed+Flipped DPO also adds the Reversed pairs, swapped, and differs from Audit DPO in the Contested and Missing
  pairs. Each row of the table adds the pairs of one more class (Contested and Missing together in the last) and
  changes the number of optimizer steps.
- **The Confirmed pairs** are mostly the less difficult ones: 68.7% of them are in the easier half of H50, and the most
  difficult tenth of H50 (3,033 pairs) is 6.5% Confirmed (196 pairs), 45.1% Reversed and 48.1% Contested [verified:
  recomputed from the pinned `pairs.parquet`; no script in the repo]. Confirmed DPO speaks to them, not to the most
  difficult pairs.
- **Size:** Confirmed DPO trains 30% more steps than Selective DPO, and Confirmed+Flipped DPO 44% more than Selective
  DPO and 27.8% fewer than Audit DPO, so each difference mixes which pairs are added with how many. A larger set can
  score higher for its size alone: Rand-50 DPO, a random half, scored 2.63 LC points below Full DPO (1.7B, GPT-4o)
  [verified: `results/eval_benchmarks.csv`]. A score above Selective DPO's is no evidence that the added pairs help, and
  a score at or below Audit DPO's is no evidence that the Contested pairs help. No size-matched control is run (Future
  work).
- **Training sets:** Confirmed DPO has every Easy-50 pair as in Selective DPO, E20's reversals with their labels, and
  the Confirmed H50 pairs (9,251) with UF's labels: 39,591 pairs. Confirmed+Flipped DPO also has the Reversed H50 pairs
  swapped as in Audit DPO (4,213, ties included); both leave out the Contested (16,514) and Missing (361) ones.
  Confirmed+Flipped DPO's 43,804 pairs are each the same pair as in Audit DPO's set, and Confirmed DPO's as in Full
  DPO's [verified: `train/bundle.py` from the pinned inputs, `results/analysis_composition.csv`].
- **Training:** Qwen3-1.7B only, chosen after the results for its larger LC gap between Audit and Selective DPO: −1.77
  points with GPT-4o (95% interval [−3.82, 0.29]) and −1.45 with DeepSeek V3.1 ([−2.94, 0.14]), against −0.31 for 0.6B
  with GPT-4o [verified: `results/analysis_comparison.csv`, DeepSeek V3.1's at commit `653081a`]. A size picked for its
  observed gap tends to overstate that gap: if part of it is chance, Audit DPO's run sits low and Selective DPO's high,
  which favours both "the Confirmed pairs hurt" and a gain of Confirmed+Flipped DPO on Audit DPO, and works against it
  beating Selective DPO. It is also the size where dropping the difficult half helped most: Full DPO trails Selective
  DPO by 4.15 LC points on 1.7B and by 1.42 on 0.6B with GPT-4o [verified: `results/eval_benchmarks.csv`], which also
  favours finding that the Confirmed pairs hurt. Seed 42, step 6's recipe, SFT checkpoint (`416063e`) and the 12
  top-level packages `requirements.txt` pins (each run's manifest lists every installed one), on one H100 PCIe like the
  compared DPO runs; `train/gpu/ref_cache.py` stops on another GPU type. Their replies are generated on that host too,
  while the compared 1.7B replies were generated on an H100 NVL [verified: `README.md`'s compute table]. The reference
  log-probs are Full DPO's, read from its published per-pair losses (`auditdpo/qwen3-1.7b-full-dpo` at `3c906ed`) by
  `ref_cache.py`, which stops unless that run trained from the same SFT checkpoint and its losses cover every pair of
  both sets; each run's manifest names that source in `ref_cache`. A new host adds run-to-run nondeterminism, which no
  rerun has measured (step 6). Qwen3-0.6B follows in Next steps 2.
- **Evaluation:** step 7's AlpacaEval 2.0 and MT-Bench, judged by GPT-4o only, on the pinned Azure endpoint, which
  still serves logprobs [verified 2026-12-27: OpenRouter's endpoint list for `openai/gpt-4o-2024-08-06`]. AlpacaEval
  needs the judge's logprobs, and no OpenRouter endpoint serves DeepSeek V3.1 with them now; the pinned CoreWeave
  endpoint is no longer listed [verified 2026-12-27: OpenRouter's endpoint list for `deepseek/deepseek-chat-v3.1` gives
  DeepInfra (fp4) and SiliconFlow (fp8), neither with `logprobs`]. MT-Bench needs no logprobs, but another provider's
  quantization would not compare with the other runs' DeepSeek scores, so DeepSeek judges neither benchmark; its cells
  are reported as missing. The runs' refused prompts are checked against step 7's and reported. Changed 2026-12-29,
  after these results: DeepSeek V4.1 Flash judges both runs too (step 7, Judges).
- **Judging session:** the 1.7B runs were judged on 2026-11-30, 15:35–15:52 UTC, Audit and Selective DPO between
  15:38 and 15:52 [verified: the pinned GPT-4o logs]; these two runs are judged after their training, in one session.
  GPT-4o does not repeat itself exactly: of 102 AlpacaEval requests sent byte-identical in two or more runs, 13 got
  preferences more than 0.05 apart, up to 0.41 on the 1–2 preference scale [verified: the pinned GPT-4o logs]. Noise
  of this kind, prompt by prompt, is inside step 8's intervals; a shift of the whole session is not, and is not
  measured.
- **Comparisons:** `post-hoc` in `results/analysis_comparison.csv`: Confirmed DPO against Selective DPO, and
  Confirmed+Flipped DPO against Confirmed DPO, Audit DPO and Selective DPO, with step 8's statistics, intervals and
  resamples; they are not among the 80 planned differences (see the differences and limits). Their compositions are
  rows of `results/analysis_composition.csv`.
- **Reading, fixed before their training:** AlpacaEval 2.0's LC win rate with GPT-4o, against Audit DPO's 18.651703
  and Selective DPO's 20.418765 [verified: `results/eval_benchmarks.csv`].

  | Confirmed DPO's LC minus Selective DPO's | Reading |
  |---|---|
  | below 0, the upper end of its 95% interval below 0 | the Confirmed pairs hurt |
  | below 0, that upper end at 0 or above | lower, within the interval |
  | 0 or above | no sign that the Confirmed pairs hurt |

  | Confirmed+Flipped DPO's LC | Reading |
  |---|---|
  | 18.651703 or less | no gain on Audit DPO |
  | above 18.651703, up to 20.418765 | gains on Audit DPO, trails Selective DPO |
  | above 20.418765, the lower end of the 95% interval of its difference from Selective DPO at 0 or below | ahead of Selective DPO, within the interval |
  | above 20.418765, that lower end above 0 | beats Selective DPO |

  At 1.7B with GPT-4o, the 95% intervals of the planned LC differences are 3.7 to 4.5 points wide [verified:
  `results/analysis_comparison.csv`], so "hurt" and "beats" need a difference of about 2 points. Neither "lower, within
  the interval" nor "no sign that the Confirmed pairs hurt" shows whether the difficult half does harm through its
  difficulty, as Selective DPO reads it, or through wrong or contested labels: the 72 extra steps can offset a harm, and
  most Confirmed pairs are the less difficult ones. "Ahead of" and "beats" compare the methods and are no evidence that
  the added pairs help (see Size). Confirmed+Flipped DPO minus Confirmed DPO is what the swapped Reversed pairs add,
  with 33 more steps; it is reported and decides nothing. Each reading is reported with the differences and their 90%
  and 95% intervals; only "hurt" and "beats" ask an interval to exclude 0, and the other readings go by the estimate
  alone. The intervals cover prompt sampling only, not seed-to-seed variation or the judging session. An LC of
  Confirmed+Flipped DPO above Audit DPO's 18.651703 is the condition for the next runs, and they are more seeds only:
  Audit, Selective, Confirmed and Confirmed+Flipped DPO alike, on Qwen3-1.7B with GPT-4o, their number and seeds fixed
  before they run. Without that gain, this study runs nothing more for them; Future work gives the full design. The raw
  win rate and MT-Bench are reported and decide nothing. The published LC stays the result, and both runs are reported
  whatever they are, beside any later seeds. Changed 2026-12-29, after these results: the next runs are those of Next
  steps.

## 7. Evaluation

- **Benchmarks:** AlpacaEval 2.0 (805 prompts) and MT-Bench (80 two-turn questions), for the SFT model and all six
  methods at both sizes: 14 runs. Judging the SFT models checks that each method improves on its starting point, and
  it enters no Q2 or Q3 comparison.
- **Judges:** GPT-4o (`openai/gpt-4o-2024-08-06`, Azure endpoint) gives the main numbers, and DeepSeek V3.1
  (`deepseek/deepseek-chat-v3.1`, CoreWeave endpoint, non-thinking mode) is a second judge from outside OpenAI, the
  panel's families and Qwen. Both run through OpenRouter on one pinned zero-data-retention endpoint each, with no
  fallbacks, and the panel's key, whose credit limit is the cap.
  - **Second judge replaced after the results (decided 2026-12-29, before it judged):** DeepSeek V4.1 Flash
    (`deepseek/deepseek-v4.1-flash-1214`, CoreWeave fp8 endpoint, zero data retention, reasoning off) judges all 16
    runs, the 14 above and step 6's two, on both benchmarks with the same protocols. No OpenRouter endpoint serves
    DeepSeek V3.1 with the logprobs AlpacaEval reads since the first runs, so V3.1 could not judge step 6's runs. Its
    scores replace DeepSeek V3.1's in every table and figure; they decide nothing, and every reading stays GPT-4o's.
    DeepSeek V3.1's calls and scores of the 14 runs, judged on 2026-11-30 and 2026-12-01 UTC, stay at
    `auditdpo/eval@1f37884` and in `results/` at commit `653081a`. DeepSeek V4.1 Flash judged the 16 runs on 2026-12-29,
    21:59–22:08 UTC: 15,434 calls, none refused or unusable, 6 MT-Bench judgments without a rating [verified: its logs,
    `results/eval_benchmarks.csv`]. It judged Next steps 2's two runs on 2026-12-30, 22:42–22:43 UTC: 1,930 calls,
    none refused or unusable, every MT-Bench judgment rated [verified: its logs, `results/eval_benchmarks.csv`]. It
    judged the nine 0.6B runs' Arena-Hard-Auto replies on 2027-01-01, 07:19–07:52 UTC: 9,015 calls, none refused or
    unusable; 15 games took a second call, and 12 of the 9,000 ended without a verdict [verified: its logs,
    `results/eval_benchmarks.csv`].
  - **Main judge replaced after the results (decided 2026-12-29, before it judged):** GPT-6 Luna (`gpt-6-luna`)
    judges in GPT-4o's place: all 16 runs on both benchmarks, and the Arena-Hard-Auto replies of Next steps 1, with
    the same protocols, except AlpacaEval's token cap (below). OpenAI shuts `gpt-4o-2024-08-06` down on 2027-01-14
    and names `gpt-6-luna` its replacement [verified: OpenAI's deprecations page and its models endpoint,
    2026-12-29]; the pinned route, Azure through OpenRouter, has its own date, which was not found. GPT-4o is retired: `eval/judge.py` sends it no call, and
    its logged calls stay published and are still scored. Step 6's reading stays GPT-4o's until it is updated. The
    tables and figures kept GPT-4o as the main judge until GPT-6 Luna had judged every run, as it has since 2026-12-30
    [verified: `results/eval_benchmarks.csv`]. Since then GPT-4o is deprecated (decided 2026-12-30, after the results):
    no table, figure or report view shows its scores, which stay in `results/eval_benchmarks.csv`, and its calls stay on
    `auditdpo/eval`, marked deprecated on its card. GPT-6 Luna runs on OpenAI's own API, not
    through OpenRouter, on the Flex tier with reasoning off and `store` false (no completion is stored), with OpenAI's
    key, whose organization's prepaid credit, with auto-recharge off, is the cap. Flex costs half of Standard: per
    million tokens, $0.05 input, $0.005 cached input, $0.0625 input written to the prompt cache for 30 minutes, and
    $0.25 output [verified: https://developers.openai.com/api/docs/pricing.md, 2026-12-29]. OpenAI's replies carry no
    cost, so each call's `cost_usd` is computed from its tokens and these prices. A 401, a 403, no credit
    (`insufficient_quota`), any 429 but Flex's no capacity (`flex_unavailable`) and a rate limit
    (`rate_limit_exceeded`), a reply from another model or tier, or one with reasoning tokens stops the run; those
    two 429s and server errors are tried again after 0, 2, 8 and 32 s, then left for the next run. A prompt OpenAI
    flags (HTTP 400, `invalid_prompt`) is left out as a content filter is. GPT-6 Luna judged the nine 1.7B runs on
    2026-12-30, 05:39–05:49 UTC: 8,683 calls, none refused or unusable, every MT-Bench judgment rated; 86 attempts
    were answered 429 for want of Flex capacity and sent again [verified: its logs, `results/eval_benchmarks.csv`]. It
    judged the nine 0.6B runs on 2026-12-30, 22:42–22:54 UTC: 8,681 calls, none refused, unusable or answered 429,
    every MT-Bench judgment rated [verified: its logs, `results/eval_benchmarks.csv`]. It judged the nine 0.6B runs'
    Arena-Hard-Auto replies on 2027-01-01, 07:19–07:59 UTC: 9,486 calls, 2 refused by the content filter, both on
    Len-50 DPO's replies; 486 games took a second call, and 2 more of the 9,000 ended without a verdict [verified: its
    logs, `results/eval_benchmarks.csv`]. Its limits [verified: a smoke test of OpenAI's API on 2026-12-29;
    https://developers.openai.com/api/docs/guides/your-data.md and
    https://developers.openai.com/api/docs/guides/flex-processing.md, read 2026-12-29]:
    - It is not zero data retention: OpenAI keeps abuse-monitoring logs for up to 30 days.
    - `gpt-6-luna` is its only snapshot id, with no dated one, and its replies carry no system fingerprint.
    - At temperature 0 it does not repeat its wording word for word, even with a seed; the ratings tried were the same.
    - At temperature 0 it returns only the chosen token's logprob, not the top 5, so AlpacaEval keeps its own
      temperature, 1. At 1, two identical calls gave the same token logprobs −10.0 and −10.5 [verified: a smoke test
      of OpenAI's API on 2026-12-30 UTC, 8 calls]. A reply with fewer top logprobs than asked is unusable.
    - AlpacaEval reads its one visible token after three hidden ones, so its AlpacaEval cap is 4 tokens, not 1: a cap
      of 1 or 2 is refused (HTTP 400), and 3 gives no visible token.
    - Flex may answer HTTP 429 when it has no capacity, and OpenAI is winding the Flex beta down, with no retirement
      date yet. Standard costs twice as much; the call key leaves the tier out, so the calls done stay done.
    - Retries wait 0, 2, 8 and 32 s, not the `retry-after-ms` or `Retry-After` header that Flex's guide asks for.
  - **Third judge added after the results (decided 2026-12-30, before it judged):** Hy4 Flash (`tencent/hy4-flash`,
    Pearl Research's fp8 endpoint, which serves the `tencent/hy4-flash-20261116` snapshot, zero data retention,
    reasoning off) judges the nine 1.7B runs on all three benchmarks with step 7's protocols, AlpacaEval's one-token
    cap included, and the 0.6B runs after them. It is outside OpenAI, the panel's families and Qwen: its architecture
    is its own (`hy_v4_flash`) and its card names no base model; its weights are public under the Tencent Hy License
    1.0, Apache 2.0 with a separate licence only for large model-as-a-service businesses [verified: `tencent/Hy4-flash`
    on Hugging Face, 2026-12-30]. It was chosen on a smoke test of these settings, not on scores: on OpenRouter's
    zero-data-retention endpoints, GLM-5.3 Flash and Mistral 5 Flash cannot switch reasoning off, Mistral Small 3.2 can
    but dates from 2025-06, and Grok costs over ten times as much [verified: smoke tests and OpenRouter's model list,
    2026-12-30]. In the smoke test a repeated AlpacaEval call gave the same logprobs, a repeated MT-Bench call the same
    rating in other words, and Arena-Hard-Auto's two games the same winner. Its scores are reported and decide
    nothing; every reading stays as fixed. Hy4 Flash judged the nine 1.7B runs on 2026-12-31, 03:31–05:05 UTC: 17,700
    calls, none refused or unusable, every MT-Bench judgment rated; 17 Arena-Hard-Auto games took a second call, and
    10 of the 9,000 ended without a verdict. It judged the nine 0.6B runs on 2026-12-31, 05:05–05:17 UTC: 8,681 calls,
    none refused or unusable, every MT-Bench judgment rated, and their Arena-Hard-Auto replies on 2027-01-01,
    07:19–08:53 UTC: 9,013 calls, none refused or unusable; 13 games took a second call, and 10 of the 9,000 ended
    without a verdict [verified: its logs, `results/eval_benchmarks.csv`].
  - **Compound score (decided 2026-12-30, after GPT-6 Luna's and DeepSeek V4.1 Flash's results, before Hy4 Flash's):**
    per run and benchmark, the mean of GPT-6 Luna's, DeepSeek V4.1 Flash's and Hy4 Flash's scores (AlpacaEval's LC
    win rate, MT-Bench's average, Arena-Hard-Auto's win rate), for runs all three judged; GPT-4o is left out. A pair's
    compound difference is the mean of the three judges' differences, with its interval from step 8's shared bootstrap
    resamples, averaged across the judges resample by resample. The plain mean gives most weight to the judge whose
    scores spread most. Reported next to each judge's; it decides nothing.
- **Protocols,** ported from each benchmark's own code at a pinned commit:
  - AlpacaEval 2.0's `weighted_alpaca_eval_gpt4_turbo` at `cd543a1`: its prompt, answer-order rule and one-token
    preference against the `gpt4_1106_preview` answers, and the raw and `length_controlled_v1` win rates with its own
    cross-validation folds.
  - MT-Bench's FastChat single-answer grading at `587d5cf`: its prompts, GPT-4's reference answers for math, reasoning
    and coding, temperature 0, at most 2,048 tokens and a `[[rating]]`; unrated turns are dropped.
  - Arena-Hard-Auto v0.1's pairwise judging at `3071ef9`, the last commit before v2.0: two games per question against
    `gpt-4-0314`'s answers, one with each side first, with its system prompt and template, at temperature 0 and at most
    4,096 tokens, with the `[[A>>B]]` labels, one follow-up turn when no label is given, a strong verdict counted as 3
    battles, and `show_result.py`'s Bradley–Terry win rate with its 100-round bootstrap. Unlike its code, a run is
    fitted and bootstrapped on its own, and a failed call is retried and left for the next run rather than judged as
    `"$ERROR$"`. Only the models in `eval/config.py`'s `ARENA_HARD_MODELS` are judged on it; batches keep their
    numbers and seeds, so adding it later generates only its own batches.
- **Decoding** follows Selective DPO, which follows SimPO's public configs: AlpacaEval is sampled at temperature 0.7
  with up to 2,048 new tokens, Arena-Hard is greedy with up to 4,096, and MT-Bench uses FastChat's temperature for the
  question's category (0.7 for writing and roleplay, 0.1 for STEM and humanities, greedy otherwise) with up to 1,024.
  Sampling keeps transformers' top-p 1 and top-k 50 for every method, while SimPO's AlpacaEval configs sample through
  vLLM, which applies no top-k; a batch holds one setting (16 prompts) and is seeded by its number; replies are
  stripped. Greedy decoding with a 1,024-token cap was tried first and dropped before any judging: 46 of 805 AlpacaEval
  and 44 of 500 Arena-Hard replies of the 1.7B SFT model hit the cap [verified: `runs/greedy_1024/`, not published],
  most of them repeating earlier text, and Qwen3's model card warns that greedy decoding causes endless repetition.
  Those replies are not judged.
- **Calls** start from the panel's statuses, under which OpenRouter's blocking 403 is `rejected`. On top of them,
  `eval/judge.py` logs any content-filter refusal (a `content_filter` finish reason or error) as `rejected` and goes
  on. An unusable reply (HTTP 400, 413 or 422 without a content filter, an AlpacaEval answer that is not one token with
  its top logprobs within the judge's cap, or an empty MT-Bench judgment) is logged as `error` and stops every judge;
  the same call unusable again on a rerun is `rejected`. Every attempt is logged in `runs/eval/<judge>/<run>.jsonl`, a
  rerun sends only the calls not done, and a call's identity is what the judge sees: model, messages, token limit,
  sampling and options.
- **Refusals:** GPT-4o's Azure content filter refused `alpaca_0096` and `alpaca_0698` in every run and `alpaca_0291` in
  0.6B Rand-50 DPO (HTTP 400, code `content_filter`; 29 calls in this step's 14 runs); DeepSeek refused none, and no
  call was unusable [verified: the pinned judge logs]. A refused prompt is left out of that run's raw win rate and LC
  fit. `n` on the AlpacaEval rows of `results/analysis_comparison.csv` counts all 805 instructions; every compared pair
  of runs misses the same prompts.
- **The length-controlled win rate's folds** deal the tied groups in numpy's introsort order, ported so it is the same
  on every platform; `results/eval_benchmarks.csv` records the numpy and scikit-learn versions and, in `ae_lc_c`, the
  regularisation C that cross-validation picked for each run. Its `ae_lc_se` is AlpacaEval's standard error of the 805
  fitted per-prompt probabilities, not a standard error of the LC win rate; the LC intervals are the bootstrap's in
  step 8. The replies, the judge calls and the per-pair losses are published as `auditdpo/eval` and pinned for `make
  reproduce`.
- **Runaway replies:** 8 AlpacaEval replies in 7 of this step's 14 runs hit the 2,048-token cap and are over 80%
  whitespace: 0.6B Selective DPO, Len-50 DPO and Rand-50 DPO (2), and 1.7B SFT, Full DPO, Rand-50 DPO (89,160
  characters) and Easy-Len-50 DPO (136,615 characters) [verified: the pinned generations]. Both judges scored all 8 as
  losses. AlpacaEval's LC divides each length gap by the run's own standard deviation, so the two long 1.7B replies
  widen it. Collapsing each whitespace run in the 8 replies to one space moves 1.7B Easy-Len-50 DPO minus Selective DPO
  from 0.07 to 0.72 (GPT-4o), with no sign change, and from 0.22 to −0.20 (DeepSeek), a sign change; both stay inside
  their 95% intervals ([−1.58, 2.16] and [−1.32, 1.36]), and every other compared LC difference moves by 0.05 or less
  [post-hoc; verified: recomputed with `alpaca_eval.lc_win_rate`, no script in the repo]. The published LC stays the
  result.
- **Primary metrics:** the raw and length-controlled win rates, the mean and standard deviation of reply length, and
  MT-Bench's turn-1, turn-2 and average scores. **Secondary metrics:** validation-loss curves, KL(π_θ ‖ π_ref) across
  sequence length, and the panel's agreement rates; the first two are not analysed (see the differences and limits).

## 8. Analysis

- **Method differences** (`analysis/comparison.py`), per model size and judge: Q2 sets Audit DPO against Full DPO and
  against Selective DPO; Q3 sets Len-50 DPO and Easy-Len-50 DPO against Selective DPO. Each gives the difference in raw
  and LC win rate and in MT-Bench score, with 90% and 95% paired-bootstrap intervals over prompts (2,000 resamples, seed
  20261129; each LC refit keeps the method's full-data regularisation). Rand-50 DPO is reported by its own scores. No
  decision rule turns a difference into a win (see the differences and limits), except for the one pair Next steps 2
  reads on 0.6B's Arena-Hard-Auto. Step 6's `post-hoc` rows use the same statistics.
- **Agreement with Selective DPO's difficulty** (`analysis/agreement.py`), fixed before any DPO result: Selective DPO
  defines difficulty as held-out validation loss, and the study uses its released scores, so this checks whether those
  scores, from 7–9B models, rank the pairs as our Qwen3 models do.
  - Primary: Spearman's ρ between our 2-fold held-out per-pair loss on the Full DPO pairs and Selective DPO's
    Qwen2.5-7B `learning_order`,
    with a 95% pair-bootstrap interval (2,000 resamples, seed 20261129).
  - Secondary: the overlap, Jaccard and Cohen's κ of the two most difficult halves (each score's own n // 2 highest,
    ties broken by `prompt_id`); the same against the Gemma, Llama and Mistral orders; the range against each order's
    single-seed columns; and the online Full DPO training loss, also as ρ inside 10 bins of training step. With
    equal-size halves, Jaccard is o / (2 − o) and κ is about 2o − 1 for overlap o, so the three carry the same
    information [verified on every triple in `analysis_agreement.json`].
  - Reading: against chance (ρ 0, overlap 0.5, Jaccard 1/3, κ 0) and against Selective DPO's agreement with itself, in
    the same file and on the same 60,679 pairs: seed against seed, ρ 0.995–0.997 for Qwen2.5-7B, Llama and Mistral but 0.81 for Gemma; base
    model against base model, ρ 0.77–0.89 and Jaccard 0.67–0.76 on the averaged scores (0.77–0.90 and 0.66–0.76 with single seeds).
- **Training-set composition** (`analysis/composition.py`): per method, the pairs from Selective DPO's difficult and
  easy halves, the labels flipped, and the difficult pairs by the panel's class, reported next to the benchmark scores.

## Results

AlpacaEval 2.0's length-controlled (LC) win rate against GPT-4 Turbo's answers, MT-Bench's average score (1–10) and
Arena-Hard-Auto's win rate against GPT-4-0314's answers (Next steps 1 and 2), per judge (— where it has not judged the
run; GPT-4o, deprecated, is left out: step 7, Judges), seed 42, from
`results/eval_benchmarks.csv` (`make reproduce` recomputes it). The paired differences with 90% and 95% intervals are in
`results/analysis_comparison.csv`.

<!-- show: eval_benchmarks.csv -->
<!-- show: analysis_comparison.csv -->

**Qwen3-1.7B:**

<!-- results: benchmarks model=qwen3-1.7b seed=42 -->

| Method | AlpacaEval LC, Luna | AlpacaEval LC, DeepSeek | AlpacaEval LC, Hy4 | MT-Bench, Luna | MT-Bench, DeepSeek | MT-Bench, Hy4 | Arena-Hard-Auto, Luna | Arena-Hard-Auto, DeepSeek | Arena-Hard-Auto, Hy4 |
|---|---|---|---|---|---|---|---|---|---|
| SFT | 14.4 | 5.6 | 8.0 | 5.12 | 4.62 | 5.22 | 5.8 | 2.8 | 3.0 |
| Full DPO | 6.7 | 5.8 | 4.9 | 5.38 | 5.21 | 5.78 | 11.9 | 7.7 | 10.1 |
| Selective DPO | 5.5 | 6.8 | 5.1 | 5.66 | 5.39 | 5.98 | 12.4 | 9.3 | 12.5 |
| Audit DPO | 7.0 | 6.5 | 6.2 | 5.46 | 5.29 | 5.89 | 11.4 | 8.0 | 10.6 |
| Rand-50 DPO | 5.4 | 5.1 | 5.1 | 5.44 | 5.06 | 5.65 | 9.8 | 6.6 | 8.8 |
| Len-50 DPO | 4.7 | 5.4 | 4.7 | 5.27 | 4.97 | 5.56 | 8.7 | 5.4 | 7.9 |
| Easy-Len-50 DPO | 6.0 | 7.0 | 5.4 | 5.73 | 5.56 | 6.06 | 11.4 | 8.0 | 11.3 |
| Confirmed DPO (post-hoc) | 7.3 | 6.9 | 6.3 | 5.61 | 5.30 | 5.84 | 11.1 | 7.5 | 10.7 |
| Confirmed+Flipped DPO (post-hoc) | 6.0 | 6.6 | 5.6 | 5.53 | 5.23 | 5.73 | 11.3 | 8.3 | 10.5 |

<!-- end results -->

The LC differences of Confirmed DPO and Confirmed+Flipped DPO (step 6) with GPT-6 Luna, from the `post-hoc` rows of
`results/analysis_comparison.csv`:

<!-- results: differences model=qwen3-1.7b seed=42 question=post-hoc -->

| Difference (1.7B, Luna) | LC points | 90% interval | 95% interval |
|---|---|---|---|
| Confirmed DPO (post-hoc) − Selective DPO | +1.83 | [0.51, 3.17] | [0.31, 3.43] |
| Confirmed+Flipped DPO (post-hoc) − Audit DPO | −1.06 | [−2.38, 0.26] | [−2.64, 0.46] |
| Confirmed+Flipped DPO (post-hoc) − Selective DPO | +0.48 | [−0.82, 1.82] | [−1.04, 2.07] |
| Confirmed+Flipped DPO (post-hoc) − Confirmed DPO (post-hoc) | −1.35 | [−2.50, −0.13] | [−2.77, 0.07] |

<!-- end results -->

Step 6's reading uses GPT-4o's LC, the main judge when its rule was set (`READING_RUN` in
`audit_dpo/analysis/config.py`). GPT-4o is now deprecated, so this reading needs to be updated:

<!-- results: readings model=qwen3-1.7b seed=42 -->

| Method | The rule's measure | Reading, from step 6's tables |
|---|---|---|
| Confirmed DPO (post-hoc) | LC minus Selective DPO's: +1.504709 | no sign that the Confirmed pairs hurt |
| Confirmed+Flipped DPO (post-hoc) | LC: 19.142975 | gains on Audit DPO, trails Selective DPO |

<!-- end results -->

Confirmed+Flipped DPO's LC is above Audit DPO's 18.651703, the condition for step 6's next runs (more seeds only).
Decided after these results (2026-12-29): the next runs are those of Next steps, in the order it gives.
Both runs were judged by GPT-4o on 2026-12-29, 09:47–09:54 UTC, and it refused the same two AlpacaEval prompts in each
(`alpaca_0096`, `alpaca_0698`) as in every 1.7B run of step 7 [verified: the pinned GPT-4o logs].

Three AlpacaEval replies hit the 2,048-token cap and are empty or over 80% whitespace: Confirmed DPO's `alpaca_0366`
(empty) and `alpaca_0390` (13,682 characters, 96.3% whitespace), and Confirmed+Flipped DPO's `alpaca_0366` (10,405
characters, 98.4% whitespace); both judges scored all three as losses [verified: the pinned generations and judge logs].
Collapsing each whitespace run in them to one space, as in step 7, moves Confirmed DPO minus Selective DPO from 1.50 to
1.59 and Confirmed+Flipped DPO's LC from 19.14 to 19.20 with GPT-4o; its other differences move by 0.06 or less,
DeepSeek's by 0.01 or less, and no reading changes [post-hoc; verified: recomputed with `alpaca_eval.lc_win_rate`, no
script in the repo]. One MT-Bench reply of Confirmed+Flipped DPO (`mt_89`, turn 1) had a special token removed in
decoding [verified: the pinned generations].

Next steps 1's check of direction on Qwen3-1.7B, from `results/analysis_direction.csv`: each pair's difference on
each benchmark with its 95% interval, and whether two benchmarks give it the same sign (— where Arena-Hard-Auto has
not run):

<!-- results: direction model=qwen3-1.7b seed=42 -->

| Difference (1.7B) | Judge | AlpacaEval LC | MT-Bench | Arena-Hard | LC and MT-Bench | Arena-Hard and LC | Arena-Hard and MT-Bench |
|---|---|---|---|---|---|---|---|
| Audit DPO − Full DPO | Luna | +0.33 [−1.21, 1.83] | +0.08 [−0.22, 0.39] | −0.47 [−2.39, 1.44] | same | opposite | opposite |
| Audit DPO − Selective DPO | Luna | +1.53 [0.04, 3.05] | −0.19 [−0.43, 0.04] | −1.03 [−3.13, 1.04] | opposite | opposite | same |
| Confirmed DPO (post-hoc) − Selective DPO | Luna | +1.83 [0.31, 3.43] | −0.04 [−0.29, 0.20] | −1.30 [−3.29, 0.59] | opposite | opposite | same |
| Confirmed+Flipped DPO (post-hoc) − Selective DPO | Luna | +0.48 [−1.04, 2.07] | −0.13 [−0.37, 0.14] | −1.14 [−3.15, 0.80] | opposite | opposite | same |
| Confirmed+Flipped DPO (post-hoc) − Confirmed DPO (post-hoc) | Luna | −1.35 [−2.77, 0.07] | −0.08 [−0.35, 0.19] | +0.16 [−1.58, 1.90] | same | opposite | opposite |
| Confirmed+Flipped DPO (post-hoc) − Audit DPO | Luna | −1.06 [−2.64, 0.46] | +0.07 [−0.19, 0.33] | −0.12 [−1.89, 1.67] | opposite | same | opposite |
| Audit DPO − Full DPO | DeepSeek | +0.65 [−0.61, 2.05] | +0.09 [−0.21, 0.38] | +0.33 [−1.10, 1.75] | same | same | same |
| Audit DPO − Selective DPO | DeepSeek | −0.28 [−1.74, 1.24] | −0.09 [−0.36, 0.19] | −1.29 [−3.03, 0.53] | same | same | same |
| Confirmed DPO (post-hoc) − Selective DPO | DeepSeek | +0.19 [−1.42, 1.76] | −0.09 [−0.42, 0.24] | −1.80 [−3.58, −0.21] | opposite | opposite | same |
| Confirmed+Flipped DPO (post-hoc) − Selective DPO | DeepSeek | −0.11 [−1.69, 1.49] | −0.16 [−0.46, 0.13] | −1.03 [−2.90, 0.73] | same | same | same |
| Confirmed+Flipped DPO (post-hoc) − Confirmed DPO (post-hoc) | DeepSeek | −0.30 [−1.54, 0.87] | −0.07 [−0.30, 0.16] | +0.78 [−0.82, 2.34] | same | opposite | opposite |
| Confirmed+Flipped DPO (post-hoc) − Audit DPO | DeepSeek | +0.17 [−1.38, 1.61] | −0.07 [−0.36, 0.22] | +0.27 [−1.44, 1.94] | opposite | same | opposite |
| Audit DPO − Full DPO | Hy4 | +1.25 [−0.05, 2.58] | +0.12 [−0.13, 0.38] | +0.58 [−1.25, 2.37] | same | same | same |
| Audit DPO − Selective DPO | Hy4 | +1.06 [−0.32, 2.53] | −0.08 [−0.31, 0.15] | −1.84 [−3.85, 0.32] | opposite | opposite | same |
| Confirmed DPO (post-hoc) − Selective DPO | Hy4 | +1.15 [−0.33, 2.62] | −0.13 [−0.39, 0.14] | −1.77 [−3.70, −0.01] | opposite | opposite | same |
| Confirmed+Flipped DPO (post-hoc) − Selective DPO | Hy4 | +0.51 [−0.90, 1.82] | −0.24 [−0.49, 0.01] | −1.96 [−3.72, −0.34] | opposite | opposite | same |
| Confirmed+Flipped DPO (post-hoc) − Confirmed DPO (post-hoc) | Hy4 | −0.64 [−1.87, 0.50] | −0.11 [−0.33, 0.09] | −0.19 [−1.78, 1.39] | same | same | same |
| Confirmed+Flipped DPO (post-hoc) − Audit DPO | Hy4 | −0.55 [−2.08, 0.89] | −0.16 [−0.43, 0.09] | −0.13 [−1.81, 1.56] | same | same | same |

<!-- end results -->

**Qwen3-0.6B:**

<!-- results: benchmarks model=qwen3-0.6b seed=42 -->

| Method | AlpacaEval LC, Luna | AlpacaEval LC, DeepSeek | AlpacaEval LC, Hy4 | MT-Bench, Luna | MT-Bench, DeepSeek | MT-Bench, Hy4 | Arena-Hard-Auto, Luna | Arena-Hard-Auto, DeepSeek | Arena-Hard-Auto, Hy4 |
|---|---|---|---|---|---|---|---|---|---|
| SFT | 5.8 | 2.9 | 5.2 | 4.41 | 3.86 | 4.46 | 1.9 | 0.7 | 0.6 |
| Full DPO | 3.4 | 2.9 | 3.7 | 4.23 | 3.76 | 4.43 | 3.4 | 1.7 | 2.5 |
| Selective DPO | 2.2 | 3.1 | 2.8 | 4.31 | 3.82 | 4.57 | 3.6 | 2.1 | 3.2 |
| Audit DPO | 2.8 | 2.8 | 3.4 | 4.38 | 3.89 | 4.56 | 3.4 | 2.1 | 2.5 |
| Rand-50 DPO | 1.9 | 2.5 | 2.4 | 4.36 | 3.87 | 4.60 | 3.0 | 2.0 | 2.0 |
| Len-50 DPO | 1.9 | 2.8 | 2.5 | 4.18 | 3.69 | 4.41 | 2.7 | 1.7 | 2.6 |
| Easy-Len-50 DPO | 2.0 | 2.6 | 2.8 | 4.26 | 3.79 | 4.54 | 3.7 | 3.2 | 3.9 |
| Confirmed DPO (post-hoc) | 2.4 | 2.8 | 3.0 | 4.31 | 3.81 | 4.70 | 2.9 | 1.5 | 3.0 |
| Confirmed+Flipped DPO (post-hoc) | 2.5 | 3.2 | 3.0 | 4.33 | 3.89 | 4.54 | 3.3 | 2.3 | 3.4 |

<!-- end results -->

The same pairs on Qwen3-0.6B, from `results/analysis_direction.csv`. Next steps 2 reads one of them, Audit − Selective
DPO with GPT-6 Luna, by its Arena-Hard-Auto interval; the other rows are reported and not read, and step 1's count of
signs is not used here:

<!-- results: direction model=qwen3-0.6b seed=42 -->

| Difference (0.6B) | Judge | AlpacaEval LC | MT-Bench | Arena-Hard | LC and MT-Bench | Arena-Hard and LC | Arena-Hard and MT-Bench |
|---|---|---|---|---|---|---|---|
| Audit DPO − Full DPO | Luna | −0.53 [−1.64, 0.54] | +0.15 [−0.12, 0.44] | +0.07 [−1.01, 1.15] | opposite | opposite | same |
| Audit DPO − Selective DPO | Luna | +0.68 [−0.33, 1.73] | +0.07 [−0.21, 0.34] | −0.16 [−1.18, 0.82] | same | opposite | opposite |
| Confirmed DPO (post-hoc) − Selective DPO | Luna | +0.25 [−0.68, 1.19] | +0.00 [−0.34, 0.36] | −0.66 [−1.74, 0.27] | zero | opposite | zero |
| Confirmed+Flipped DPO (post-hoc) − Selective DPO | Luna | +0.30 [−0.72, 1.30] | +0.02 [−0.28, 0.33] | −0.27 [−1.45, 0.90] | same | opposite | opposite |
| Confirmed+Flipped DPO (post-hoc) − Confirmed DPO (post-hoc) | Luna | +0.05 [−0.94, 1.01] | +0.02 [−0.27, 0.28] | +0.39 [−0.62, 1.50] | same | same | same |
| Confirmed+Flipped DPO (post-hoc) − Audit DPO | Luna | −0.38 [−1.37, 0.60] | −0.05 [−0.34, 0.24] | −0.11 [−1.14, 0.92] | same | same | same |
| Audit DPO − Full DPO | DeepSeek | −0.02 [−0.95, 0.89] | +0.13 [−0.16, 0.41] | +0.40 [−0.30, 1.16] | opposite | opposite | same |
| Audit DPO − Selective DPO | DeepSeek | −0.26 [−1.28, 0.70] | +0.07 [−0.21, 0.36] | +0.06 [−0.65, 0.76] | opposite | opposite | same |
| Confirmed DPO (post-hoc) − Selective DPO | DeepSeek | −0.27 [−1.25, 0.73] | −0.01 [−0.34, 0.34] | −0.59 [−1.37, 0.11] | same | same | same |
| Confirmed+Flipped DPO (post-hoc) − Selective DPO | DeepSeek | +0.11 [−1.08, 1.35] | +0.07 [−0.22, 0.37] | +0.18 [−0.52, 1.00] | same | same | same |
| Confirmed+Flipped DPO (post-hoc) − Confirmed DPO (post-hoc) | DeepSeek | +0.38 [−0.63, 1.37] | +0.08 [−0.18, 0.33] | +0.76 [0.04, 1.57] | same | same | same |
| Confirmed+Flipped DPO (post-hoc) − Audit DPO | DeepSeek | +0.37 [−0.64, 1.49] | +0.00 [−0.31, 0.31] | +0.12 [−0.62, 0.88] | zero | same | zero |
| Audit DPO − Full DPO | Hy4 | −0.28 [−1.19, 0.57] | +0.13 [−0.13, 0.39] | −0.00 [−0.77, 0.73] | opposite | same | opposite |
| Audit DPO − Selective DPO | Hy4 | +0.57 [−0.42, 1.59] | −0.01 [−0.27, 0.26] | −0.74 [−1.65, 0.07] | opposite | opposite | same |
| Confirmed DPO (post-hoc) − Selective DPO | Hy4 | +0.15 [−0.75, 1.12] | +0.13 [−0.19, 0.46] | −0.24 [−1.18, 0.64] | same | opposite | opposite |
| Confirmed+Flipped DPO (post-hoc) − Selective DPO | Hy4 | +0.13 [−0.93, 1.23] | −0.03 [−0.31, 0.24] | +0.11 [−0.76, 1.05] | opposite | same | opposite |
| Confirmed+Flipped DPO (post-hoc) − Confirmed DPO (post-hoc) | Hy4 | −0.02 [−0.91, 0.84] | −0.16 [−0.41, 0.08] | +0.35 [−0.52, 1.28] | same | opposite | opposite |
| Confirmed+Flipped DPO (post-hoc) − Audit DPO | Hy4 | −0.44 [−1.45, 0.62] | −0.02 [−0.31, 0.27] | +0.85 [0.07, 1.74] | same | opposite | opposite |

<!-- end results -->

GPT-4o's AlpacaEval judgments depend on which answer comes first. AlpacaEval's rule shows the reply first for 406 of
the 805 prompts, the same prompts in every run. Raw win rate with the reply shown first / second [post-hoc,
2026-12-30; verified: recomputed from `runs/eval/judgments_alpaca_eval.parquet`, no script in the repo]:

| Runs | GPT-4o | GPT-6 Luna | DeepSeek V4.1 Flash |
|---|---|---|---|
| nine 1.7B runs | 27.5% / 4.3% | 6.5% / 6.0% | 7.1% / 5.1% |
| seven 0.6B runs | 11.9% / 2.7% | — | 3.5% / 2.5% |
| 1.7B SFT | 5.0% / 2.3% | 8.4% / 8.3% | 3.7% / 2.2% |
| 1.7B Full DPO | 27.1% / 4.0% | 7.0% / 6.3% | 7.3% / 5.1% |

GPT-4 Turbo, AlpacaEval 2.0's judge, and GPT-6 Luna on the same replies: three pairs of AlpacaEval leaderboard models, a
model and its DPO or SimPO version, fixed by their names before any verdict was read. GPT-4 Turbo's verdicts are those
the leaderboard saved; GPT-6 Luna judged the replies with step 7's AlpacaEval protocol on 2026-12-31, 05:38–05:43 UTC:
4,827 calls, none refused or unusable, $0.32; three replies identical to the reference are ties, as AlpacaEval scores
them. LC win rate (%), and raw win rate with the model's answer shown first / second [post-hoc, 2026-12-30; verified:
recomputed from the leaderboard's annotations at AlpacaEval commit `cd543a1` and GPT-6 Luna's logs in
`runs/leaderboard/gpt-6-luna/`, by the scripts beside them in `runs/leaderboard/scripts/`, not in the repo. GPT-4
Turbo's LC from its saved verdicts, by `alpaca_eval.lc_win_rate`, is within 0.03 of the leaderboard's for all six, and
`alpaca_eval.switched` gives the order of every saved verdict with a clear choice. SimPO's paper names
Meta-Llama-3-8B-Instruct as its starting model, Snorkel's card Mistral-7B-Instruct-v0.2; phi-2-dpo's repository is no
longer public]:

| Model | LC, GPT-4 Turbo | LC, GPT-6 Luna | First / second, GPT-4 Turbo | First / second, GPT-6 Luna |
|---|---|---|---|---|
| phi-2-sft | 5.9 | 12.3 | 0.6% / 7.5% | 7.5% / 8.4% |
| phi-2-dpo | 7.8 | 5.0 | 3.5% / 12.1% | 4.7% / 4.5% |
| Meta-Llama-3-8B-Instruct | 22.9 | 16.3 | 13.9% / 31.4% | 14.1% / 18.0% |
| Llama-3-Instruct-8B-SimPO | 44.7 | 26.0 | 28.7% / 52.5% | 20.9% / 29.8% |
| Mistral-7B-Instruct-v0.2 | 17.1 | 14.8 | 6.8% / 22.8% | 11.5% / 14.3% |
| Snorkel-Mistral-PairRM-DPO | 26.4 | 9.2 | 25.6% / 34.3% | 8.4% / 12.0% |

Per prompt, the two judges' preferences correlate at r 0.15 to 0.24. GPT-4 Turbo's raw win rate is higher with the
model's answer shown second in all twelve leaderboard models checked: these six, tulu-2-dpo 7B, 13B and 70B,
gemma-2-9b-it-DPO and -SimPO, and Conifer-7B-DPO [post-hoc; verified: the same annotations].

## Differences and limits

| The study | Why |
|---|---|
| one seed (42) per method and size: 12 DPO runs | the course deadline and budget |
| max length 1,024 and prompt 512 from Selective DPO's recipe, under TRL 0.24.0's `keep_end` with no `max_completion_length`: every prompt keeps its last 512 tokens, then the chosen and the rejected sequence each keep their last 1,024 tokens, separately. TRL 0.11.4, which that recipe ran (its README at `52653aa`), cut the prompt only when prompt + longer answer > 1,024, and then cut both answers to their first 512 tokens. 277 pairs (0.46%) have an answer of over 1,024 tokens with its three end tokens, so that side keeps no prompt [verified: `chosen_tokens` and `rejected_tokens` in the pinned `pair_losses_train.parquet`]. 2,020 pairs (3.3%) have a side over 1,024 tokens after the prompt cut: Full and Audit DPO 3.3%, Selective DPO 3.8%, Rand-50 3.3%, Len-50 4.0%, Easy-Len-50 2.7% [agent-reported: prompts counted with a pure-Python copy of the Qwen3 tokenizer that matched every logged answer count]. The same truncation holds for the reference log-probs, the 2-fold check and all 12 DPO runs | TRL 0.24.0's defaults (`train/gpu/config.py`); the difference from TRL 0.11.4 was found after training |
| AlpacaEval 2.0 and MT-Bench for every run; Arena-Hard-Auto judged after the other two, first for the nine Qwen3-1.7B runs (Next steps 1), then for the nine Qwen3-0.6B runs (Next steps 2) | at first, budget: judging it was estimated at $67–119 and generating it at 6.5–9.8 H100 hours for the seven 1.7B models, and about as much again for 0.6B [agent-reported] |
| validation curves and KL: each run's validation curves and logs are in its model repo's `run/` folder (`val_metrics.json`, `train_log.jsonl`) at the revisions pinned in `train/gpu/pins.json`, not analysed in `results/`. Validation DPO loss falls throughout for Full, Audit, Rand-50 and Len-50 DPO at both sizes; for Selective DPO and Easy-Len-50 DPO it falls from 0.693 to its lowest at step 100 and then rises to the end: Selective DPO 0.659 to 0.691 (0.6B) and 0.629 to 0.665 (1.7B), Easy-Len-50 DPO 0.671 to 0.700 (0.6B) and 0.629 to 0.674 (1.7B) [verified: `run/val_metrics.json` of the 12 DPO models]. The logged `kl/*` values are means of log π_θ − log π_ref on the dataset's chosen and rejected answers, per answer and per token, not an estimate of KL(π_θ ‖ π_ref), so no KL by sequence length is reported | a KL estimate needs replies sampled from the policy; the curves are published as logged; decided after training |
| benchmark judges GPT-6 Luna, DeepSeek V4.1 Flash and Hy4 Flash, and the deprecated GPT-4o, where the leaderboards use GPT-4 Turbo (AlpacaEval) and GPT-4 (MT-Bench) | the scores compare our runs with each other, not with the leaderboards; the LC fit still regularises toward AlpacaEval's GPT-4 Turbo length baselines and takes its per-instruction difficulty from GPT-4 Turbo's judgments of AlpacaEval's leaderboard models (`eval/alpaca_eval.py`), and every judge gets GPT-4's MT-Bench reference answers |
| Selective DPO's kept half comes from its released Qwen2.5-7B order, not from 2-fold DPO scoring of Qwen3 models on our SFT model; the 2-fold check of step 8 measures how well the two agree. Selective DPO's own trainer goes through the kept half from easy to difficult; every method here, Selective DPO included, sees its pairs in random order | the released order is the selection Selective DPO published, and using it trains no scoring models; random order for every method separates which pairs are kept from the order they are seen in |
| no decision rule for Q2 and Q3: none was fixed before the results, so every difference is reported as an estimate with 90% and 95% intervals; Next steps 2 reads one pair on 0.6B's Arena-Hard-Auto, by a rule fixed before its judgments | a candidate for Q3 (two methods are "≈" when the 90% interval of their LC difference lies within ±2 points) was proposed but not adopted in time |
| no correction for multiple comparisons: `results/analysis_comparison.csv` holds 80 planned differences (2 sizes × 2 judges × 4 comparisons × 5 statistics), and 12 of their 95% intervals exclude 0 [verified]; its `post-hoc` rows (step 6) are not counted. The intervals resample prompts for one trained model per method, so they leave out seed-to-seed variation | none was planned; a correction chosen after the results would be post hoc |
| agreement within Part F and within Part A [Review] | added after the panel results were seen |
| agreement of our per-pair losses with Selective DPO's scores, from a 2-fold check that differs from Selective DPO's protocol: one split and seed (theirs 2–3), each fold's final checkpoint (theirs the mean of 4–5; one run's last checkpoint gives ρ 0.996 against that mean in their Qwen2.5-7B file), full fine-tuning (theirs LoRA), learning rate 8e-7 and batch 128 (theirs 6e-6 and 256 for Qwen2.5-7B, 3e-5 and 512 for the others, from their reference-model recipes), and Qwen3-0.6B/1.7B (theirs 7–9B) | checks that Selective DPO's scores, from 7–9B models, rank the pairs as our models do |
| the second judge, DeepSeek V3.1 for the 14 runs of step 7 (its calls and scores: `auditdpo/eval@1f37884`, `results/` at commit `653081a`), replaced by DeepSeek V4.1 Flash for all 16 runs (18 with Next steps 2's). Over step 7's seven runs per size, V3.1 ranked the runs as GPT-4o did at 1.7B (Spearman's ρ 1.00 on LC and on MT-Bench) and nearly so at 0.6B (0.86, 0.75); V4.1 Flash gives 0.89 and 0.96 at 1.7B, and 0.04 and −0.25 at 0.6B, where its LC spans 2.5–3.1 [verified: recomputed from `results/eval_benchmarks.csv`, V3.1's at commit `653081a`] | decided 2026-12-29, after the results and before the new judge ran: no OpenRouter endpoint serves V3.1 with the logprobs AlpacaEval reads, so it could not judge step 6's two runs, and one second judge for every run keeps the tables complete. The new judge's numbers decide nothing |
| Confirmed DPO and Confirmed+Flipped DPO on Qwen3-1.7B (step 6) | added after the first results: whether the difficult pairs all three judges back still hurt training (a course TA's question), and whether also keeping the swapped Reversed pairs, without the Contested ones, moves Audit DPO's score toward Selective DPO's; post-hoc pilots |
| GPT-6 Luna in place of GPT-4o as the main benchmark judge, for every run (step 7, Judges); step 6's reading stays GPT-4o's | decided 2026-12-29, after the results and before it judged: the team wants one judge that stays available for the runs of the coming months, at the lowest price; OpenAI shuts `gpt-4o-2024-08-06` down on 2027-01-14 and names `gpt-6-luna` its replacement [verified: OpenAI's deprecations page] |
| GPT-4o's scores left out of every table, figure and report view; they stay in `results/eval_benchmarks.csv`, and its calls on `auditdpo/eval`, marked deprecated; step 6's reading stays GPT-4o's until it is updated | decided 2026-12-30, after the results: GPT-4o judges no new run (step 7, Judges) |
| Hy4 Flash as a third judge and the compound score of GPT-6 Luna, DeepSeek V4.1 Flash and Hy4 Flash (step 7, Judges) | decided 2026-12-30, after GPT-6 Luna's and DeepSeek V4.1 Flash's results, which disagree, and before Hy4 Flash judged; neither decides anything |
| the runs after step 6: those of Next steps, in place of its "more seeds only" | decided 2026-12-29, after step 6's results: a third benchmark first checks whether the direction AlpacaEval and MT-Bench give holds, before more seeds and larger runs |
| Qwen3-8B's SFT in micro-batches of 2 packs, 32 to a step, with gradient checkpointing off, where Qwen3-0.6B's and 1.7B's ran 8 × 8 with it on: the same data, effective batch 64, learning rate, schedule and loss, with each step's gradient summed in bf16 over 32 micro-batches instead of 8, so rounded more often; DPO's settings unchanged | decided 2027-01-01 UTC, before any 8B result: on the NVIDIA B200, 10 timed steps of each of four settings (`train/gpu/timing.py`, 61,921 tokens a step in each) took 7.18 s a step at 2 × 32 against 15.50 s at 8 × 8 with checkpointing, and the losses logged at steps 1, 5 and 10, under a 12-step run's learning rate schedule, agreed within 5e-4, step 1's before any update [verified: `runs/qwen3-8b/timing/41f539046cc9/`, the host's run of 2027-01-01 UTC] |

## Rules for every step

- **Sources.** The TA's advice gave the same prompt for judges and authors, forced choice, both orders, several
  agreement measures and the precision of the flips; the Review gave the length baseline, Part F, and α and AC1 next to
  κ; L14 gave Part A and PPI. A design change needs a stated reason and the team's go-ahead.
- **Fixed before results.** The prompt, the flip rule, the audit draw and every analysis above were fixed before the
  results of the panel run, the training and the evaluation were seen, except the per-part agreement, the
  missing decision rule, the reporting of the secondary metrics, the post-hoc check of the runaway replies, the two
  methods of step 6 added after the first results, the second judge's replacement, the main judge's replacement, the
  runs after step 6 (Next steps), their reading with GPT-6 Luna, the check of GPT-4o's answer order, the third judge
  and the compound score, all marked as such above.
- **Blinding.** Nobody reads the panel answers, `annotations/audit_draw.csv` or a panel result until all three label
  files are back, and no script prints a verdict before scoring.
- **Human labels come only from the authors,** in one blinded 100-pair audit: no crowdworkers, no new dataset and no AI
  labels in the authors' place.
- **Nothing is dropped.** Failed runs, errors, missing verdicts and unfavourable results are all reported.
- **Claims:**
  - Say *panel-reversed* until the precision rule of step 4 allows *mislabeled*: the panel is not the truth.
  - "Difficult" already means the model disagrees with the label, so more reversals in the difficult half are expected
    (the in-class "tautological" point). The result is the *size* and *makeup* of the difficult half (mislabeled,
    contested or difficult) and whether fixing beats dropping.
  - Prior work to cite, not claim: Self-Curation (`lee2025preference`, flipping every flagged UF label), Yeh et al.
    (`yeh2024reliable`, `yeh2025clean`), Skywork-Reward-V2 (`liu2026skyworkrewardv2`, which flipped its discarded
    pool) and Fantastic Bugs (`truong2025fantastic`). Selective DPO itself ran a label-flipping baseline on UF
    (Table 1, "only marginal" gains).
  - Words to avoid: "first to flip rather than drop", "small-margin pairs are noise", "new theory".
  - Before the paper and the workshop submission, re-check the gap against new related work.

## Roles

| Person | Owns |
|---|---|
| Ivan | Selective DPO baselines; Audit DPO judge pipeline |
| Keshav | DPO training pipeline; evaluation pipeline |
| Wen | Data ingestion; length-control experiments and analysis |
| All | Experiments, analysis, figures, code and paper |

## Engineering system design

<!-- show: figure_engineering.pdf -->

## Notes

- 70 of the 60,679 training pairs have an empty answer in UltraFeedback itself (9 chosen, 61 rejected); they are kept.
- DPO's policy and reference keep fp32 weights with bf16 compute: in bf16 an update of 5e-6 (more than the DPO learning
  rate of 8e-7) leaves up to 96.7% of Qwen3-1.7B-Base's weight-matrix entries unchanged, and one of 2e-5 up to 87.0%
  [agent-reported: counted once on the GPU host as |w| · 2⁻⁸ > update; no script]. The SFT models were trained with
  bf16 weights at a peak learning rate of 2e-5; every method starts from the same SFT model.
- The LC win rate's five folds deal AlpacaEval's tied groups in numpy's introsort order, ported
  (`alpaca_eval.tie_order`) so it is the same on every platform, and match AlpacaEval's leaderboard; numpy's own argsort
  breaks the tie differently on x86-64 (Linux and Windows), whatever sort kind it is asked for.

## Next steps

Decided 2026-12-29, after step 6's results, in place of its "more seeds only". Each step's rules are fixed before it
runs, unless the step says otherwise.

1. Arena-Hard-Auto on the nine Qwen3-1.7B models (SFT and the eight DPO methods), judged by GPT-6 Luna and DeepSeek
   V4.1 Flash, to check direction: whether the sign of each pair's difference in its win rate
   against gpt-4-0314 matches AlpacaEval's and MT-Bench's. The pairs: Audit − Full, Audit − Selective, Confirmed −
   Selective, Confirmed+Flipped − Selective, Confirmed+Flipped − Confirmed and Confirmed+Flipped − Audit DPO. With
   GPT-4o, AlpacaEval's LC and MT-Bench give the same sign for the first five and opposite signs for the last [verified:
   `results/analysis_comparison.csv`]. Its generation, judging and scoring code is in the repository and tested. A
   model's Arena-Hard-Auto is judged last, once every run of that model has its replies and every other call on
   them is done: `eval/judge.py` refuses its calls before then, and only the models in `eval/config.py`'s
   `ARENA_HARD_MODELS` are judged and scored on it (decided 2026-12-30, before any Arena-Hard-Auto call: first for
   both sizes together, then for each model on its own, so that Qwen3-1.7B does not wait for Qwen3-0.6B).
   Its rules, fixed on 2026-12-29 before any Arena-Hard-Auto reply was generated:
   - **Replies:** step 7's Arena-Hard-Auto decoding (greedy, up to 4,096 new tokens, 16 prompts a batch) from the nine
     models at the commits `train/gpu/pins.json` pins, all on one host and one GPU type (`qwen3-1.7b-arena-hard`,
     `train/gpu/README.md`). A greedy reply depends on its batch: on the host, the run's first batch replayed gave the
     same 16 replies, while the same 16 prompts in a batch of 32 gave 11 different ones, each parting from the saved
     reply after 1 to 924 characters [verified: a replay on the host, 2026-12-30 UTC]. Only Arena-Hard-Auto's batches
     are generated: each run's 885 published AlpacaEval and MT-Bench lines stay, byte for byte, the first lines of its
     `generations.jsonl`, and `eval/judge.py` and `eval/publish.py` stop if a published reply or judge log changed.
     Every reply is kept as generated, those cut at the cap included.
   - **Judging:** GPT-6 Luna and DeepSeek V4.1 Flash, by step 7's Arena-Hard-Auto protocol. GPT-6 Luna gives the
     reading, in GPT-4o's place (step 7, Judges); DeepSeek V4.1 Flash is reported and decides nothing, and so are Hy4
     Flash and the compound score, added after the reading (step 7, Judges).
   - **Differences:** each pair's difference in win rate against `gpt-4-0314`, with step 8's paired bootstrap over the
     500 questions, both games of a question together. Arena-Hard-Auto's resamples are drawn after AlpacaEval's and
     MT-Bench's, so no published interval changes. These 12 differences are not among step 8's 80 planned ones.
   - **Reading, with GPT-6 Luna:** of the first five pairs above, count those whose Arena-Hard-Auto difference has
     the sign of GPT-6 Luna's LC difference: 4 or 5, the same direction; 3, unclear; 2 or fewer, against.
     MT-Bench's signs and DeepSeek V4.1 Flash's are reported and decide nothing, and Confirmed+Flipped − Audit DPO
     is reported and not read. The reading decides nothing by itself: the team decides Arena-Hard-Auto for 0.6B and
     step 3 after it. The five pairs are those whose LC and MT-Bench differences have the same sign with GPT-4o;
     with GPT-6 Luna, two of them do (Audit − Full and Confirmed+Flipped − Confirmed DPO) [verified:
     `results/analysis_direction.csv`], so the pairs stay as named and the sign read is LC's (decided 2026-12-30,
     after GPT-6 Luna's AlpacaEval and MT-Bench results and before any Arena-Hard-Auto judgment).
   - **What it cannot show:** each method ran once (seed 42), so a seed effect looks like a method effect on every
     benchmark; and the same judge, GPT-6 Luna, scores all three benchmarks, two of them against GPT-4 models' answers,
     so their agreement is not three independent checks.
2. The remaining runs at seed 42, decided 2026-12-29 to run alongside step 1, before its reading: Confirmed DPO and
   Confirmed+Flipped DPO on Qwen3-0.6B, with the SFT checkpoint and recipe of the other 0.6B runs, on one
   A100-SXM4-80GB like them, judged on AlpacaEval and MT-Bench by GPT-6 Luna and DeepSeek V4.1 Flash; GPT-6 Luna also
   judges the seven earlier 0.6B runs. No reading rule from before their results is recorded for 0.6B's AlpacaEval and
   MT-Bench, so they are reported as estimates only. Arena-Hard-Auto for the nine 0.6B models: decided 2026-12-30 PST,
   after step 1's reading and these results and before any 0.6B Arena-Hard-Auto reply, with step 1's rules for the
   replies, the judging and the differences (`qwen3-0.6b-arena-hard`, answered 2026-12-31 to 2027-01-01 UTC on one
   A100-SXM4-80GB [verified: each run's `gen_summary_arena_hard.json`, and the host's log, not published]). Its reading
   was fixed on 2027-01-01 UTC, after the last of these replies and before any of them was judged. Known by then: 0.6B's
   and 1.7B's AlpacaEval and MT-Bench results, 1.7B's Arena-Hard-Auto, and the 0.6B replies themselves: their lengths,
   how many end in a loop, and each run's share cut at 4,096 tokens, Audit DPO's 8.6% and Selective DPO's 6.8%
   [verified: `share_hit_cap` in `gen_summary_arena_hard.json`]. The cut replies alone were expected to cost Audit DPO
   at most about 0.3 points against Selective DPO [agent-reported: estimated from 1.7B's judgments].
   - **One pair is read, with GPT-6 Luna:** Audit − Selective DPO, in `results/analysis_direction.csv`, once GPT-6 Luna
     has answered or refused every call on these replies. If the 95% interval of its difference in win rate
     (`ah_ci95_low` to `ah_ci95_high`) lies above 0, Audit DPO is clearly higher; if it lies below 0, clearly lower;
     otherwise there is no clear difference.
   - **The rest is reported and not read,** also where an interval leaves out 0: every other pair, DeepSeek V4.1
     Flash, Hy4 Flash, each run's share of cut replies, and the compound score once it is computed.
   - **Step 1's count of signs is not used:** with no true difference between the methods, it would still say "the same
     direction" about 24% of the time and "against" 50% [agent-reported: simulated from 1.7B's judgments].
   - **What it cannot show:** at win rates of 3 to 6%, assumed for 0.6B, the interval leaves out 0 only if the measured
     difference is about 0.9 to 1.5 points or more, and a true difference of that size is missed about half the time
     [agent-reported: simulated from 1.7B's judgments], so "no clear difference" does not mean the two are equal. Each
     method ran once, so a clear difference is one between these two models, not between the two methods.
   - **Read on 2027-01-01 UTC: no clear difference.** With every one of GPT-6 Luna's calls on these replies answered or
     refused, Audit − Selective DPO is −0.16 points, 95% interval [−1.18, 0.82] [verified:
     `results/analysis_direction.csv`]. The two win rates are 3.4% and 3.6% [verified: `results/eval_benchmarks.csv`].
     The rule above was pushed at 07:18 UTC (commit `4ee5cc0`), before the first judgment at 07:19 UTC [verified: a team
     clone's git reflog, not published, first fetched the branch at 07:18:32 UTC by its clock, already holding `4ee5cc0`;
     the judges' first attempt on these replies is at 07:19:07 UTC, `eval/deepseek-v4.1-flash/` in the pinned eval].
   - **Reported and not read:** `results/analysis_comparison.csv` holds 24 differences on 0.6B's Arena-Hard-Auto (eight
     pairs, three judges), with no correction for multiple comparisons. Three 95% intervals leave out 0, none of them
     GPT-6 Luna's: Easy-Len-50 − Selective DPO, +1.07 [0.17, 2.13], and Confirmed+Flipped − Confirmed DPO, +0.76
     [0.04, 1.57], with DeepSeek V4.1 Flash; Confirmed+Flipped − Audit DPO, +0.85 [0.07, 1.74], with Hy4 Flash. Replies
     cut at 4,096 tokens: SFT 14.2%, Full 9.6%, Selective 6.8%, Audit 8.6%, Rand-50 13.2%, Len-50 16.2%, Easy-Len-50
     7.2%, Confirmed 6.6% and Confirmed+Flipped DPO 7.4% [verified: `ah_share_at_cap` in
     `results/eval_benchmarks.csv`].
3. More seeds (each method ran once per size, seed 42), hyperparameter tuning (every method uses Selective DPO's
   recipe for Qwen2.5-7B: β 0.01, learning rate 8e-7, batch 128, with no search for Qwen3) and maybe a larger Qwen3
   model.

In parallel: verifiable rewards in math, a course TA's suggestion.

## Future work

- Placebo flips: random or length-matched flips of as many labels as Audit DPO flips, to test whether its gain
  comes from which labels it flips.
- Confirmed DPO and Confirmed+Flipped DPO in full, needed whatever their pilots show: both sizes, three seeds of them
  and of Audit and Selective DPO, and controls. For Confirmed DPO: its
  set cut by hash rank to Selective DPO's 30,340 pairs, for the same number of steps, and Selective DPO's set with 9,251
  difficult pairs that are not Confirmed, as many from each quarter of H50 as the Confirmed ones, with UF's labels. For
  Confirmed+Flipped DPO: Audit DPO's set without a hash-rank random 16,875 of its 26,126 difficult pairs that are not
  reversed.
- Pareto curves of each metric against average reply length: one run per method gives one point, not a curve.
