"""Publish the training-subset table on Hugging Face and print the pin to paste into audit_dpo/config.py.

Run: nice .venv/bin/python -B -m experiment_03_length_vs_hardness.publish_subsets
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from audit_dpo import config, huggingface
from experiment_03_length_vs_hardness import build_subsets

REPO = "length-subsets"
FILE = "length_subsets.csv"
CARD = """---
license: mit
---
# Length subsets

Four training subsets of UltraFeedback-binarized (train_prefs), one row per pair (prompt_id) with a 0/1 column
each: in_easy50, in_rand50, in_len50, in_easylen50. Built by experiment_03_length_vs_hardness/build_subsets.py
in https://github.com/IvanDobrovolsky/audit_dpo.
"""


def pin_entry(commit: str) -> str:
    """Return the ``config.INPUTS`` entry that pins the published table at ``commit``."""
    repo = f"{config.HF_ORG}/{REPO}"
    pin = {"repo": repo, "revision": commit, "file": FILE, "local": f"data/hf/datasets/{repo}/{commit}/{FILE}"}
    fields = "".join(f'        "{k}": "{v}",\n' for k, v in pin.items())
    return f'    "{build_subsets.PUBLISHED}": {{\n{fields}    }},'


def main() -> None:
    """Build the table, upload it with its card, and print the commit id and the pin."""
    csv_text, _ = build_subsets.build_all()
    with tempfile.TemporaryDirectory() as tmp:
        table = Path(tmp) / FILE
        table.write_bytes(csv_text.encode("utf-8"))
        commit = huggingface.upload(REPO, table, FILE, CARD)
    print(f"published {config.HF_ORG}/{REPO} at commit {commit}")
    print("paste into INPUTS in audit_dpo/config.py:")
    print(pin_entry(commit))


if __name__ == "__main__":
    main()
