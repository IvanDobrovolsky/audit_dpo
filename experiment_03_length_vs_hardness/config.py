"""Settings of Experiment 3: its results folder and the rules of the training subsets for the length runs."""

import audit_dpo.config

RESULTS = audit_dpo.config.REPO_ROOT / "experiment_03_length_vs_hardness" / "results"
N_GROUPS = 10  # equal-count length groups
LEN50_CELLS = ["len_group", "longer", "regime"]  # Len-50 copies Easy-50's count in each cell of these columns
DRAW = 0  # 0 = one draw for every training seed; k >= 1 redraws Rand-50 and Len-50 with purposes "<subset>-d<k>"
