"""Settings of Experiment 2: the pairs each method trains on, where they are published, the bundle, and the comparison."""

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
# Agreement with Selective DPO's released difficulty scores (agreement_with_selective_dpo.py).
SELECTIVE_DPO_ORDERS = {  # base model -> its pin in audit_dpo.config.INPUTS; Qwen2.5-7B's is the one Easy-50 uses
    "qwen-2.5-7b": "selector",
    "gemma": "selector_gemma",
    "llama": "selector_llama",
    "mistral": "selector_mistral",
}
PRIMARY_ORDER = "qwen-2.5-7b"
PER_PAIR_LOSSES = {  # under RUNS_DIR/<model>/: the 2-fold held-out loss is Selective DPO's measure, the other secondary
    "heldout_2fold": "hardness_2fold/seed42/pair_losses_heldout.parquet",
    "online_full_dpo": "full_dpo/seed42/pair_losses_train.parquet",
}
TRAINED_MODELS = ("qwen3-0.6b", "qwen3-1.7b")
BOOTSTRAP_REPLICATES = 2000  # pairs resampled with replacement, as in Experiment 1
BOOTSTRAP_SEED = 20261129  # fixed before any DPO result exists
