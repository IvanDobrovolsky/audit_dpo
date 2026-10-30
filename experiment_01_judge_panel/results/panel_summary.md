# Experiment 1 (judge panel): protocol metrics

Spend: $1.72 (cap $6.00)

| Judge | Valid (of OK calls) | API errors | B1 CC both orders correct (RB2) | PF position-following RB2 | PF E20 | Chooses longer (UF H20) |
|---|---|---|---|---|---|---|
| J1 | 100.0% [99.6, 100.0] (1034/1034) | 0 | 70.2% [61.6, 77.7] (85/121) | 25.6% [18.7, 34.1] (31/121) | 4.6% [2.4, 8.5] (9/197) | 63.8% [59.0, 68.4] (254/398) |
| J2 | 99.7% [99.2, 99.9] (1031/1034) | 0 | 72.9% [64.2, 80.1] (86/118) | 22.0% [15.5, 30.3] (26/118) | 8.1% [5.1, 12.8] (16/197) | 68.1% [63.4, 72.5] (271/398) |
| J3 | 99.5% [98.9, 99.8] (1029/1034) | 0 | 72.7% [64.2, 79.9] (88/121) | 22.3% [15.8, 30.5] (27/121) | 11.7% [7.9, 17.0] (23/196) | 70.8% [66.1, 75.1] (279/394) |

**H20_nontie**: counts {'AO_order_inconsistent': 93, 'AJ_judges_disagree': 7, 'Confirmed': 46, 'Reversed': 49, 'AM_missing': 4}; Reversed 24.6% [19.2, 31.1] (49/199); Confirmed 23.1% [17.8, 29.4] (46/199); reversals with UF-rejected longer 81.6% [68.6, 90.0] (40/49) vs base rate 48.2%
**E20_nontie**: counts {'Confirmed': 154, 'AJ_judges_disagree': 4, 'AO_order_inconsistent': 38, 'AM_missing': 1}; Reversed 0.0% [0.0, 1.9] (0/197); Confirmed 78.2% [71.9, 83.4] (154/197); reversals with UF-rejected longer n/a vs base rate 24.9%

D (Reversed H20 - E20): 24.6 pp [18.8, 31.1]
