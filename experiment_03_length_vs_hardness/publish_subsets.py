"""Publish the training-subset table on Hugging Face (token in /etc/secrets/hf) and log the revision to pin."""

import logging

import audit_dpo.log
from audit_dpo import config, huggingface
from experiment_03_length_vs_hardness import build_subsets

logger = logging.getLogger(__name__)

REPO = "length-subsets"
CARD = """---
license: mit
---
# Length subsets

Four training subsets of UltraFeedback-binarized (train_prefs), one row per pair (prompt_id) with a 0/1 column
each: in_easy50, in_rand50, in_len50, in_easylen50. Built by experiment_03_length_vs_hardness/build_subsets.py
in https://github.com/IvanDobrovolsky/audit_dpo.
"""


def main() -> None:
    """Build the table, upload it with its card in one commit, and log the commit to pin."""
    table, _ = build_subsets.build()
    commit = huggingface.upload(REPO, {"README.md": CARD, config.INPUTS["length_subsets"].file: table})
    logger.info("published %s/%s at commit %s", config.HF_ORG, REPO, commit)
    logger.info('set revision="%s" in INPUTS["length_subsets"] in audit_dpo/config.py, then run make data', commit)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
