"""Publish the DPO training sets on Hugging Face, one config per method (token in /etc/secrets/hf)."""

import json
import logging

import audit_dpo.config
import audit_dpo.log
from audit_dpo import huggingface
from audit_dpo.train import bundle

logger = logging.getLogger(__name__)

REPO = "dpo-training-sets"

SOURCES = {
    "full_dpo": "every ranked pair of UltraFeedback-binarized train_prefs",
    "selective_dpo": "`in_easy50` of auditdpo/length-subsets",
    "audit_dpo": "every pair, with chosen and rejected swapped on the `flip` pairs of auditdpo/panel",
    "rand50_dpo": "`in_rand50` of auditdpo/length-subsets",
    "len50_dpo": "`in_len50` of auditdpo/length-subsets",
    "easylen50_dpo": "`in_easylen50` of auditdpo/length-subsets",
}


def card(rows: dict[str, int]) -> str:
    """Return the dataset card: one config per method with its train split and the shared validation split."""
    configs = "".join(
        f"- config_name: {m}\n  data_files:\n  - split: train\n    path: {m}.parquet\n"
        "  - split: validation\n    path: validation.parquet\n"
        for m in audit_dpo.config.METHODS
    )
    table = "\n".join(f"| `{m}` | {rows[m]:,} | {SOURCES[m]} |" for m in audit_dpo.config.METHODS)
    return f"""---
license: mit
configs:
{configs}---
# DPO training sets

The six DPO training sets in https://github.com/IvanDobrovolsky/audit_dpo, one config per method, each with
the same validation split ({rows["validation"]:,} pairs of UltraFeedback-binarized test_prefs). The pairs are in TRL's
conversational preference format: `prompt` is the user turn, `chosen` and `rejected` the assistant turns, and
`prompt_id` is UltraFeedback's. `manifest.json` gives the rows of each file and the pinned inputs they come from.

| Config | Train pairs | Built from |
|---|---|---|
{table}
"""


def main() -> None:
    """Build the sets from the pinned inputs and upload them with the card in one commit."""
    files = bundle.files()
    rows = json.loads(files["manifest.json"])["rows"]
    huggingface.upload(REPO, {"README.md": card(rows), **files})


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
