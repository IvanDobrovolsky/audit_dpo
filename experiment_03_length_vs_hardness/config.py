"""Settings of the training subsets for the length runs."""

VERSION = 1
# A separate copy of the global seed, so a new judge-panel seed cannot quietly redraw these subsets.
SEED = "dpo-margin-audit|phase0|v1"
SIZE = 30340  # every subset has |Easy-50| = n_pairs - h50 pairs
N_GROUPS = 10
LEN50_CELLS = ["len_group", "longer", "regime"]
DRAW = 0  # 0 = one draw for every training seed; k >= 1 redraws with purpose "<base>-d<k>"
PURPOSES = {"rand50": "rand50", "len50": "len50"}
