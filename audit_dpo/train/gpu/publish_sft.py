"""Publish the chosen model's finished SFT checkpoint to Hugging Face as auditdpo/<model>-sft (run on the GPU host)."""

import json
import logging
import sys
from pathlib import Path

import common
import config
from huggingface_hub import HfApi

logger = logging.getLogger(__name__)


def model_card(manifest: dict[str, object], repo_id: str) -> str:
    """Return a Hugging Face model card with the run's pins and hyperparameters."""
    return f"""---
license: apache-2.0
base_model: {manifest["base_model"]}
datasets:
- {manifest["sft_dataset"]}
tags:
- sft
- qwen3
- audit-dpo
---
# {repo_id}

Shared SFT reference checkpoint of https://github.com/IvanDobrovolsky/audit_dpo.

| Field | Value |
|---|---|
| Base model | `{manifest["base_model"]}` @ `{manifest["base_model_revision"]}` |
| SFT dataset | `{manifest["sft_dataset"]}` @ `{manifest["sft_dataset_revision"]}` |
| Training examples | {manifest["n_train"]} |
| Max length | {manifest["max_length"]} |
| Learning rate | {manifest["lr"]} |
| Effective batch size | {manifest["effective_batch_size"]} |
| Seed | {manifest["seed"]} |
| Final train loss | {manifest["train_loss"]} |

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("{repo_id}")
model = AutoModelForCausalLM.from_pretrained("{repo_id}", torch_dtype="auto")
```

To train DPO from it, set the model's `sft_model_repo = "{repo_id}"` and `sft_model_revision` in
`audit_dpo/train/gpu/config.py`.
"""


def publish(folder: Path, repo_id: str) -> str:
    """Upload folder/model with its model card, then the run's logs under run/; return the commit to pin."""
    if not common.is_done(folder):
        sys.exit(f"publish_sft: no finished SFT run at {folder}")
    if not Path(config.HF_TOKEN_FILE).is_file():
        sys.exit(f"publish_sft: put a Hugging Face token that can write to {config.HF_ORG} in {config.HF_TOKEN_FILE}")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    (folder / "model" / "README.md").write_text(model_card(manifest, repo_id), encoding="utf-8")
    hub = HfApi(token=Path(config.HF_TOKEN_FILE).read_text(encoding="utf-8").strip())
    hub.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)
    hub.upload_folder(
        folder_path=str(folder / "model"), repo_id=repo_id, repo_type="model", commit_message="Upload SFT checkpoint"
    )
    commit = hub.upload_folder(
        folder_path=str(folder),
        path_in_repo="run",
        allow_patterns=["manifest.json", "val_metrics.json", "train_log.jsonl", "done.json"],
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload SFT run logs",
    )
    return str(commit.oid)


def main() -> None:
    """Publish out/<model>/sft/seed<seed>/model once, and record the commit in published.json, which the laptop pins."""
    folder, repo_id = common.run_dir("sft", config.SEEDS[0]), f"{config.HF_ORG}/{config.MODEL_SLUG}-sft"
    if (folder / "published.json").is_file():
        logger.info("publish_sft: %s is published; skipping", folder)
        return
    commit = publish(folder, repo_id)
    url = f"https://huggingface.co/{repo_id}/tree/{commit}"
    common.write_json(folder / "published.json", {"repo": repo_id, "revision": commit, "url": url})
    logger.info("published %s at %s; the laptop's pipeline pins it in pins.json from published.json", repo_id, commit)


if __name__ == "__main__":
    common.setup_logging()
    main()
