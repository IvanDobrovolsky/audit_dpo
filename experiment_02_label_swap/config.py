"""Settings of Experiment 2's data: which pairs each method trains on, where they are published, and the bundle."""

import audit_dpo.config

DATA = audit_dpo.config.REPO_ROOT / "runs" / "exp2" / "data"  # a local copy of the published files
RUNS_DIR = audit_dpo.config.REPO_ROOT / "runs" / "exp2"  # rsync'd GPU run outputs
RESULTS = audit_dpo.config.REPO_ROOT / "experiment_02_label_swap" / "results"
TRAINING = audit_dpo.config.REPO_ROOT / "experiment_02_label_swap" / "training"  # the GPU host's code, packed as it is
BUNDLE = audit_dpo.config.REPO_ROOT / "runs" / "exp2" / "training_bundle.tar"  # training/ and dataset.json
TRAINING_SETS = "dpo-training-sets"  # on huggingface.co/auditdpo, one config per method
TRAINING_SETS_REVISION = "170c3d02551571b22eea2c667e5f73d2b1eb18e0"  # the commit publish.py logs; the bundle needs it
# The length-subsets column each method keeps; None keeps every pair.
METHODS = {
    "full_dpo": None,
    "selective_dpo": "in_easy50",
    "audit_dpo": None,
    "rand50_dpo": "in_rand50",
    "len50_dpo": "in_len50",
    "easylen50_dpo": "in_easylen50",
}
FLIPPED = "audit_dpo"  # the method that swaps the answers of the pairs the panel flips
