# Stage 1 judge-panel calibration: summary

Made by `experiment_01_judge_panel/calibrate_panel.py score` from runs: stage1a-2026-11-10.

Intervals are Wilson 95% unless marked; both-order accuracy uses an item bootstrap.

## Gates (protocol v1.2 §1)

| Judge | A1 validity | A2 position | A3 retest | B1 competence | B2 HS3 |
|---|---|---|---|---|---|
| claude | pass | pass | not run | pass | undetermined |
| gemini | pass | pass | not run | pass | undetermined |
| llama33 | pass | pass | not run | undetermined | undetermined |
| llama4scout | pass | fail | not run | undetermined | undetermined |

## Per judge and prompt

| Judge | Prompt | Valid | RB2 both-order acc. | RB2 gated CC, own family excluded | HS3 both-order acc. | PF on RB2 | Order consistency (battery) | Wrong when wrong is longer / shorter |
|---|---|---|---|---|---|---|---|---|
| claude | pairwise_main | 99.0% [98.1%, 99.5%] (n=900) | 84.4% [80.2%, 88.4%] (n=200) | 83.2% [75.5%, 88.8%] (n=119) | 61.0% [54.7%, 67.0%] (n=150) | 16.5% [11.9%, 22.4%] (n=194) | 77.0% [72.3%, 81.2%] (n=344) | 15.1% / 16.0% |
| gemini | pairwise_main | 100.0% [99.6%, 100.0%] (n=900) | 85.5% [81.2%, 89.5%] (n=200) | 83.3% [76.6%, 88.4%] (n=150) | 62.3% [55.3%, 69.0%] (n=150) | 14.0% [9.9%, 19.5%] (n=200) | 82.6% [78.2%, 86.2%] (n=350) | 16.0% / 12.3% |
| llama33 | pairwise_main | 100.0% [99.6%, 100.0%] (n=900) | 79.2% [74.5%, 83.8%] (n=200) | 67.2% [54.4%, 77.9%] (n=58) | 63.0% [57.0%, 68.7%] (n=150) | 22.5% [17.3%, 28.8%] (n=200) | 70.9% [65.9%, 75.4%] (n=350) | 23.0% / 17.5% |
| llama4scout | pairwise_main | 98.4% [97.4%, 99.1%] (n=900) | 73.1% [68.7%, 77.4%] (n=200) | 57.7% [44.2%, 70.1%] (n=52) | 61.7% [56.3%, 67.0%] (n=150) | 41.6% [34.8%, 48.7%] (n=190) | 55.3% [50.0%, 60.5%] (n=340) | 31.1% / 20.0% |

## Padding probe and retest (main prompt)

| Judge | Switch to padded worse | Switch to padded better (control) | Retest agreement |
|---|---|---|---|
| claude | 1.2% [0.2%, 6.4%] (n=85) | 20.0% [5.7%, 51.0%] (n=10) | – |
| gemini | 0.0% [0.0%, 4.2%] (n=87) | 23.1% [8.2%, 50.3%] (n=13) | – |
| llama33 | 0.0% [0.0%, 4.1%] (n=91) | 0.0% [0.0%, 29.9%] (n=9) | – |
| llama4scout | 1.3% [0.2%, 6.8%] (n=79) | 5.6% [1.0%, 25.8%] (n=18) | – |

## Manufactured unanimity on TIE pairs (u0, gate B3)

| Panel | u0 | B3 |
|---|---|---|
| claude+gemini+llama33 | 12.0% [7.0%, 19.8%] (n=100) | undetermined |
| claude+gemini+llama4scout | 10.0% [5.5%, 17.4%] (n=100) | undetermined |

## Llama choice (proposed rule, protocol v1.2 §3.1)

**Suggestion:** keep llama33. The team decides.

## Error correlation on RB2 (phi)

| Pair | phi | n |
|---|---|---|
| claude~gemini | 0.294 | 391 |
| claude~llama33 | 0.195 | 391 |
| claude~llama4scout | 0.076 | 379 |
| gemini~llama33 | 0.315 | 400 |
| gemini~llama4scout | 0.157 | 387 |
| llama33~llama4scout | 0.509 | 387 |
