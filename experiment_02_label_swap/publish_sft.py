"""Publish the shared SFT checkpoint to Hugging Face at auditdpo/qwen3-0.6b-sft (token in /etc/secrets/hf)."""

import json
import logging
import sys
from pathlib import Path

from huggingface_hub import HfApi

import audit_dpo.config
import audit_dpo.log
from experiment_02_label_swap import config

logger = logging.getLogger(__name__)


def model_card(manifest: dict[str, object], repo_id: str) -> str:
    """Return a Hugging Face model card with training pins, hyperparameters, and teammate usage instructions."""
    base = manifest.get("base_model", "Qwen/Qwen3-0.6B-Base")
    base_rev = manifest.get("base_model_revision", "")
    dataset = manifest.get("sft_dataset", "HuggingFaceH4/ultrachat_200k")
    ds_rev = manifest.get("sft_dataset_revision", "")
    return f"""---
license: apache-2.0
base_model: {base}
datasets:
- {dataset}
tags:
- sft
- dpo
- qwen3
- audit-dpo
---
# {repo_id}

Shared SFT reference checkpoint for Experiment 2 of https://github.com/IvanDobrovolsky/audit_dpo.

## Provenance

| Field | Value |
|---|---|
| Base model | `{base}` @ `{base_rev}` |
| SFT dataset | `{dataset}` @ `{ds_rev}` |
| Training examples | {manifest.get("n_train", "unknown")} |
| Max length | {manifest.get("max_length", 1024)} |
| Learning rate | {manifest.get("lr", 2e-5)} |
| Effective batch size | {manifest.get("effective_batch_size", 64)} |
| Seed | {manifest.get("seed", 42)} |
| Final train loss | {manifest.get("train_loss", "n/a")} |

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "{repo_id}"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto")
```

To reuse this checkpoint in `experiment_02_label_swap/training/`, set `SFT_MODEL_REPO = "{repo_id}"` and
`SFT_MODEL_REVISION` in `experiment_02_label_swap/training/config.py`.
"""


def publish_checkpoint(sft_run_dir: Path, repo_name: str = config.SFT_REPO) -> str:
    """Upload sft_run_dir/model and a generated README.md to HF_ORG/repo_name; return the commit SHA."""
    model_dir = sft_run_dir / "model"
    manifest_path = sft_run_dir / "manifest.json"
    if not model_dir.is_dir() or not manifest_path.is_file():
        sys.exit(f"publish_sft: missing {model_dir} or {manifest_path}; rsync SFT outputs from the GPU host first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    repo_id = f"{audit_dpo.config.HF_ORG}/{repo_name}"
    (model_dir / "README.md").write_text(model_card(manifest, repo_id), encoding="utf-8")
    token = Path(audit_dpo.config.HF_TOKEN_FILE).read_text(encoding="utf-8").strip()
    hub = HfApi(token=token)
    hub.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)
    commit = hub.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload Experiment 2 shared SFT checkpoint",
    )
    return str(commit.oid)


def main() -> None:
    """Publish runs/exp2/qwen3-0.6b/sft/seed42/model to Hugging Face and log the commit SHA to pin."""
    commit = publish_checkpoint(config.SFT_LOCAL_DIR)
    repo_id = f"{audit_dpo.config.HF_ORG}/{config.SFT_REPO}"
    logger.info("published %s at commit %s", repo_id, commit)
    logger.info('set SFT_MODEL_REPO = "%s" and SFT_MODEL_REVISION = "%s" in training/config.py', repo_id, commit)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
