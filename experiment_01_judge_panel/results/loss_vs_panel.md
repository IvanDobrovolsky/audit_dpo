# Experiment 1 follow-up: Selective DPO's loss vs the panel's verdicts

Exploratory, $0, no API calls; output of `experiment_01_judge_panel/analyze_loss.py`. The tests and readout rules were fixed before
the results were seen and then checked by an independent review (see the script header). A mean validation
loss above ln 2 ≈ 0.693 means the mean held-out implicit-reward margin of the reference models is negative,
i.e. tilted toward the UF-rejected response; the tilt is small. Caveats: H20 non-tie pairs only, n = 195; the
Experiment 1 items overlap the calibration sample; a panel reversal is not yet a verified label error (82% of
reversals favour the longer response); reference models, judges and the UF labeller are all LLMs.

## Pre-specified tests

| Test | Rule | Result |
|---|---|---|
| T1 loss gradient (Qwen2.5-7B) | reversal trend z > 0 and p < 0.05; top tertile above bottom | **yes** (monotone: **yes**) |
| T2 survives length | length-adjusted loss OR, CI above 1 | **yes** |
| T3 other selectors | unadjusted loss OR > 1 for all four orderings | **yes** |
| T4 contested share flat (pre-registered as 'blind to ambiguity'; see below) | contested AUROC in [0.40, 0.60] and trend p > 0.05, all four | **yes** |

## Added after review (not pre-specified)

- **Multiple testing.** Holm-adjusted p over the 20 directional tests (5 per ordering): Qwen2.5-7B max 0.011; Gemma max 0.000; Llama max 0.001; Mistral max 0.215
- **The labeller's own score gap.** Median UF score gap (chosen minus rejected) is 1.0 for panel-reversed pairs and 2.5 for confirmed ones, so reversals concentrate where GPT-4 scored the two responses as close. Qwen loss OR adjusted for the gap: 1.50 [1.07, 2.10]; for gap and length: 1.53 [1.09, 2.16].
- **Score ties across the full frame** (not judged by the panel): the share of UF score ties by Qwen loss decile is 6%, 7%, 7%, 8%, 9%, 10%, 13%, 15%, 18%, 26% (decile 1 to 10). AUROC of loss for tie vs non-tie: Qwen2.5-7B 0.65 [0.65, 0.66]; Gemma 0.69 [0.68, 0.70]; Llama 0.67 [0.66, 0.68]; Mistral 0.65 [0.65, 0.66].
- **Same-family judges.** Llama ordering without J3 (n = 199, 60 reversed): OR 3.22 [2.13, 4.89], trend p = 0.0000; Mistral ordering without J1 (n = 195, 52 reversed): OR 1.50 [1.10, 2.04], trend p = 0.0473.
- **The contested proxy.** It is mostly a judge's two orders disagreeing (93 of 100 contested pairs), so it measures judge uncertainty, not ambiguity in general. Its AUROC CI and the split by panel class, per ordering: Qwen2.5-7B vs not 0.47 [0.39, 0.55], vs confirmed 0.60, vs reversed 0.35, chi-square by tertile p = 0.60; Gemma vs not 0.49 [0.41, 0.57], vs confirmed 0.70, vs reversed 0.29, chi-square by tertile p = 0.92; Llama vs not 0.49 [0.41, 0.57], vs confirmed 0.69, vs reversed 0.30, chi-square by tertile p = 0.68; Mistral vs not 0.47 [0.39, 0.55], vs confirmed 0.55, vs reversed 0.40, chi-square by tertile p = 0.29. Contested pairs sit between confirmed and reversed pairs on loss.
- **Size of the tilt.** Median implied probability of the UF-chosen response, exp(-mean loss): H20 0.489, H50 0.498, E20 0.530. Pairs with every checkpoint's loss above ln 2: all 6437/60679 = 11% [10, 11], H50 6437/30339 = 21% [21, 22], H20 5407/12135 = 45% [44, 45].

## Full frame (Qwen2.5-7B ordering): pairs with a negative mean margin (mean loss > ln 2)

H20 is the top 20% by this loss, so its 100% follows from 31% of all pairs lying above ln 2.

| Slice | Share |
|---|---|
| All (N = 60,679) | 18951/60679 = 31% [31, 32] |
| E20 | 0/12135 = 0% [0, 0] |
| H50 (discarded half) | 18951/30339 = 62% [62, 63] |
| H20 | 12135/12135 = 100% [100, 100] |

## Qwen2.5-7B ordering (H20 non-tie sample, n = 195)

| Loss tertile | Loss range | Reversed | Confirmed | Contested |
|---|---|---|---|---|
| 1 | 0.701–0.710 | 9/65 = 14% [7, 24] | 21/65 = 32% [22, 44] | 35/65 = 54% [42, 65] |
| 2 | 0.710–0.724 | 15/65 = 23% [15, 35] | 20/65 = 31% [21, 43] | 30/65 = 46% [35, 58] |
| 3 | 0.724–0.862 | 25/65 = 38% [28, 51] | 5/65 = 8% [3, 17] | 35/65 = 54% [42, 65] |

- Trend (Cochran–Armitage): reversed z = 3.24, p = 0.0012; confirmed z = -3.31, p = 0.0009; contested z = 0.00, p = 1.0000
- AUROC of loss: reversed vs confirmed 0.77 [0.67, 0.86]; contested vs not 0.47 [0.39, 0.55]
- Odds ratio of reversal per SD of loss: 1.72 [1.22, 2.43]; adjusted for log length ratio: 1.74 [1.23, 2.46] (length OR 1.83 [1.25, 2.67]); adjusted for the UF score gap: 1.50 [1.07, 2.10]; for gap and length: 1.53 [1.09, 2.16]
- Spearman(loss, log length ratio) = 0.10; sample pairs with mean loss > ln 2: 195/195 = 100% [98, 100]

## Gemma ordering (H20 non-tie sample, n = 195)

| Loss tertile | Loss range | Reversed | Confirmed | Contested |
|---|---|---|---|---|
| 1 | 0.481–0.750 | 5/65 = 8% [3, 17] | 26/65 = 40% [29, 52] | 34/65 = 52% [40, 64] |
| 2 | 0.751–0.885 | 15/65 = 23% [15, 35] | 16/65 = 25% [16, 36] | 34/65 = 52% [40, 64] |
| 3 | 0.887–1.920 | 29/65 = 45% [33, 57] | 4/65 = 6% [2, 15] | 32/65 = 49% [37, 61] |

- Trend (Cochran–Armitage): reversed z = 4.85, p = 0.0000; confirmed z = -4.54, p = 0.0000; contested z = -0.35, p = 0.7256
- AUROC of loss: reversed vs confirmed 0.86 [0.78, 0.94]; contested vs not 0.49 [0.41, 0.57]
- Odds ratio of reversal per SD of loss: 2.60 [1.74, 3.90]; adjusted for log length ratio: 2.81 [1.84, 4.30] (length OR 2.02 [1.35, 3.02]); adjusted for the UF score gap: 2.34 [1.56, 3.51]; for gap and length: 2.55 [1.67, 3.91]
- Spearman(loss, log length ratio) = 0.07; sample pairs with mean loss > ln 2: 161/195 = 83% [77, 87]

## Llama ordering (H20 non-tie sample, n = 195)

| Loss tertile | Loss range | Reversed | Confirmed | Contested |
|---|---|---|---|---|
| 1 | 0.552–0.721 | 7/65 = 11% [5, 21] | 27/65 = 42% [30, 54] | 31/65 = 48% [36, 60] |
| 2 | 0.721–0.766 | 15/65 = 23% [15, 35] | 14/65 = 22% [13, 33] | 36/65 = 55% [43, 67] |
| 3 | 0.767–1.116 | 27/65 = 42% [30, 54] | 5/65 = 8% [3, 17] | 33/65 = 51% [39, 63] |

- Trend (Cochran–Armitage): reversed z = 4.04, p = 0.0001; confirmed z = -4.54, p = 0.0000; contested z = 0.35, p = 0.7256
- AUROC of loss: reversed vs confirmed 0.84 [0.76, 0.92]; contested vs not 0.49 [0.41, 0.57]
- Odds ratio of reversal per SD of loss: 2.57 [1.75, 3.79]; adjusted for log length ratio: 2.67 [1.78, 4.01] (length OR 1.89 [1.26, 2.82]); adjusted for the UF score gap: 2.38 [1.60, 3.54]; for gap and length: 2.50 [1.65, 3.80]
- Spearman(loss, log length ratio) = 0.14; sample pairs with mean loss > ln 2: 156/195 = 80% [74, 85]

## Mistral ordering (H20 non-tie sample, n = 195)

| Loss tertile | Loss range | Reversed | Confirmed | Contested |
|---|---|---|---|---|
| 1 | 0.530–0.739 | 14/65 = 22% [13, 33] | 18/65 = 28% [18, 40] | 33/65 = 51% [39, 63] |
| 2 | 0.743–0.874 | 11/65 = 17% [10, 28] | 16/65 = 25% [16, 36] | 38/65 = 58% [46, 70] |
| 3 | 0.876–1.673 | 24/65 = 37% [26, 49] | 12/65 = 18% [11, 30] | 29/65 = 45% [33, 57] |

- Trend (Cochran–Armitage): reversed z = 2.02, p = 0.0432; confirmed z = -1.24, p = 0.2152; contested z = -0.70, p = 0.4828
- AUROC of loss: reversed vs confirmed 0.66 [0.55, 0.77]; contested vs not 0.47 [0.39, 0.55]
- Odds ratio of reversal per SD of loss: 1.55 [1.13, 2.13]; adjusted for log length ratio: 1.93 [1.34, 2.78] (length OR 2.24 [1.48, 3.38]); adjusted for the UF score gap: 1.49 [1.08, 2.07]; for gap and length: 1.87 [1.29, 2.71]
- Spearman(loss, log length ratio) = -0.26; sample pairs with mean loss > ln 2: 165/195 = 85% [79, 89]
