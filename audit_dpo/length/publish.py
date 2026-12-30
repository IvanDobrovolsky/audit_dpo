"""Publish the training-subset table on Hugging Face (token in /etc/secrets/hf) and log the revision to pin."""

import logging

import audit_dpo.log
from audit_dpo import config, huggingface
from audit_dpo.length import subsets

logger = logging.getLogger(__name__)

REPO = "length"
CARD = """---
license: mit
---
# Length subsets

Four training subsets of UltraFeedback-binarized (train_prefs), one row per pair (prompt_id) with a 0/1 column
each: in_easy50, in_rand50, in_len50, in_easylen50. Built by audit_dpo/length/subsets.py
in https://github.com/IvanDobrovolsky/audit_dpo.
"""


def main() -> None:
    """Build the table, upload it with its card in one commit, and log the commit to pin."""
    table, _ = subsets.build()
    commit = huggingface.upload(REPO, {"README.md": CARD, config.INPUTS["length_subsets"].file: table})
    logger.info('pin revision="%s" in audit_dpo/config.py\'s length_subsets, then make data', commit)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
