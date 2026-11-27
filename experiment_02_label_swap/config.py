"""Settings of Experiment 2's data: which pairs each method trains on, and where the training files go."""

import audit_dpo.config

DATA = audit_dpo.config.REPO_ROOT / "runs" / "exp2" / "data"  # <method>.parquet, validation.parquet, manifest.json
# The length-subsets column each method keeps; None keeps every pair.
METHODS = {
    "dpo": None,
    "selective_dpo": "in_easy50",
    "audit_dpo": None,
    "rand50": "in_rand50",
    "len50": "in_len50",
    "easylen50": "in_easylen50",
}
FLIPPED = "audit_dpo"  # the method that swaps the answers of the pairs the panel flips
