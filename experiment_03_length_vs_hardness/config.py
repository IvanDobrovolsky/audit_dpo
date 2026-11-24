"""Settings of Experiment 3: its results folder and the training subsets for the length runs."""

import audit_dpo.config

RESULTS = audit_dpo.config.REPO_ROOT / "experiment_03_length_vs_hardness" / "results"
VERSION = 1
SIZE = 30340  # every subset has |Easy-50| = n_pairs - h50 pairs
N_GROUPS = 10
LEN50_CELLS = ["len_group", "longer", "regime"]
DRAW = 0  # 0 = one draw for every training seed; k >= 1 redraws with purpose "<base>-d<k>"
PURPOSES = {"rand50": "rand50", "len50": "len50"}
