"""Publish the DPO training sets on Hugging Face, one config per method (token in /etc/secrets/hf)."""

import json
import logging

import audit_dpo.config
import audit_dpo.log
from audit_dpo import huggingface
from audit_dpo.train import bundle

logger = logging.getLogger(__name__)

REPO = "train"

SOURCES = {
    "full_dpo": "every ranked pair of UltraFeedback-binarized train_prefs",
    "selective_dpo": "`in_easy50` of auditdpo/length",
    "audit_dpo": "every pair, with chosen and rejected swapped on the `flip` pairs of auditdpo/panel",
    "rand50_dpo": "`in_rand50` of auditdpo/length",
    "len50_dpo": "`in_len50` of auditdpo/length",
    "easylen50_dpo": "`in_easylen50` of auditdpo/length",
    "confirmed_dpo": "`selective_dpo` and the H50 pairs auditdpo/panel classes Confirmed; added after the first"
    " results",
    "confirmedflipped_dpo": "`confirmed_dpo` and the H50 pairs auditdpo/panel classes Reversed, swapped as in"
    " `audit_dpo`; added after the first results",
}


def card(rows: dict[str, int]) -> str:
    """Return the dataset card: one config per method with its train split and the shared validation split."""
    configs = "".join(
        f"- config_name: {m}\n  data_files:\n  - split: train\n    path: {m}.parquet\n"
        "  - split: validation\n    path: validation.parquet\n"
        for m in audit_dpo.config.TRAINING_SETS
    )
    table = "\n".join(f"| `{m}` | {rows[m]:,} | {SOURCES[m]} |" for m in audit_dpo.config.TRAINING_SETS)
    return f"""---
license: mit
configs:
{configs}---
# DPO training sets

The DPO training sets in https://github.com/IvanDobrovolsky/audit_dpo, one config per method, each with
the same validation split ({rows["validation"]:,} pairs of UltraFeedback-binarized test_prefs). The pairs are in TRL's
conversational preference format: `prompt` is the user turn, `chosen` and `rejected` the assistant turns, and
`prompt_id` is UltraFeedback's. `manifest.json` gives the rows of each file and the pinned inputs they come from.
H50, the difficult pairs, is the half that Selective DPO's released Qwen2.5-7B order ranks most difficult.

Licence: MIT, as UltraFeedback. The `audit_dpo` and `confirmedflipped_dpo` sets swap the difficult pairs where all three
judges of auditdpo/panel, Llama 3.3 70B among them, prefer the rejected answer; `confirmed_dpo` keeps a difficult pair
only where all three prefer the chosen answer, and `confirmedflipped_dpo` only where all three prefer the same answer;
built with Llama ([Llama 3.3 licence](https://github.com/meta-llama/llama-models/blob/main/models/llama3_3/LICENSE)).

| Config | Train pairs | Built from |
|---|---|---|
{table}
"""


def main() -> None:
    """Build the sets from the pinned inputs and upload them with the card in one commit."""
    files = bundle.files()
    rows = json.loads(files["manifest.json"])["rows"]
    commit = huggingface.upload(REPO, {"README.md": card(rows), **files})
    logger.info('pin revision="%s" in audit_dpo/config.py\'s training_sets, then make data', commit)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
