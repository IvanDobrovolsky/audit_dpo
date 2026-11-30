"""Settings of the training step: where the training sets, the GPU code and its bundle go, and its per-pair losses."""

import audit_dpo.config

DATA = audit_dpo.config.RUNS_DIR / "data"  # a local copy of the published files
GPU = audit_dpo.config.REPO_ROOT / "audit_dpo" / "train" / "gpu"  # the GPU host's code, packed as it is
BUNDLE = audit_dpo.config.RUNS_DIR / "training_bundle.tar"  # gpu/ and dataset.json
PER_PAIR_LOSSES = {  # under RUNS_DIR/<model>/: the 2-fold held-out loss is Selective DPO's measure, the other secondary
    "heldout_2fold": "hardness_2fold/seed42/pair_losses_heldout.parquet",
    "online_full_dpo": "full_dpo/seed42/pair_losses_train.parquet",
}
