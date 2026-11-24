"""Publish the training-subset table on Hugging Face (token in /etc/secrets/hf) and print the revision to pin."""

from audit_dpo import config, huggingface
from experiment_03_length_vs_hardness import build_subsets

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
    """Build the table, upload it with its card in one commit, and print the commit to pin."""
    table, _ = build_subsets.build()
    commit = huggingface.upload(REPO, {"README.md": CARD, config.INPUTS["length_subsets"]["file"]: table})
    print(f"published {config.HF_ORG}/{REPO} at commit {commit}")
    print(f'set INPUTS["length_subsets"]["revision"] = "{commit}" in audit_dpo/config.py, then run make data')


if __name__ == "__main__":
    main()
