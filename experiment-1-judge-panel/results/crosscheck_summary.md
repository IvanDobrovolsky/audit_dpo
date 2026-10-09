# Diagnostic: reproducibility and cross-model check

Diagnostic spend $1.98. Records 1465; non-200: Counter()

## 1. Re-run of the original judges (same prompts, temperature 0)
- J1: same answer as the first run 100% [96-100] (100/100)
- J2: same answer as the first run 99% [94-100] (95/96)
- J3: same answer as the first run 96% [90-98] (96/100)

## 2. Other models on the same pairs (both orders)
| Model | H20 order-consistent | On the 49 panel-Reversed pairs: also reverses (both orders) | keeps GPT-4 label (both orders) | On panel-Confirmed pairs: agrees (both orders) |
|---|---|---|---|---|
| SONNET5 | 83% [75-89] (92/111) | 89% [77-95] (41/46) | 0% [0-8] (0/46) | 91% [80-97] (42/46) |
| GPT41 | 77% [69-84] (88/114) | 82% [69-91] (37/45) | 2% [0-12] (1/45) | 91% [79-96] (40/44) |
| GEMFL | 81% [73-87] (95/117) | 80% [66-89] (36/45) | 9% [4-21] (4/45) | 84% [71-91] (41/49) |
| GLMAIR | 76% [68-82] (94/124) | 94% [83-98] (46/49) | 0% [0-7] (0/49) | 90% [79-96] (46/51) |

Panel-Reversed pairs by number of the 4 other models that also reverse them in both orders: {1: 2, 2: 6, 3: 18, 4: 23} (of 49)
Reversed by >= 3 of 4 other models: 84% [71-91] (41/49)
Of those, UF-rejected (now preferred) response is longer: 80% [66-90] (33/41)
