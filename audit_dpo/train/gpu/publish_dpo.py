"""Publish each finished DPO checkpoint and run artifacts to Hugging Face (run on the GPU host)."""

import json
import logging
import sys
from pathlib import Path

import common
import config
from huggingface_hub import HfApi

logger = logging.getLogger(__name__)

RUN_PATTERNS = [
    "manifest.json",
    "val_metrics.json",
    "train_log.jsonl",
    "done.json",
    "pair_losses_train.parquet",
    "pair_losses_val.parquet",
]
GEN_PATTERNS = ["generations.jsonl", "gen_summary.json", "generations_done.json"]
HARDNESS_PATTERNS = ["pair_losses_heldout.parquet", "manifest.json", "done.json"]
LLAMA_LICENCE = "https://github.com/meta-llama/llama-models/blob/main/models/llama3_3/LICENSE"
BUILT_WITH_LLAMA = {  # what three judges, Llama 3.3 70B among them, decided in each set built from their verdicts
    "audit_dpo": "have their labels swapped where the pair is difficult and three judges, Llama 3.3 70B among them, all"
    " preferred the rejected answer",
    "confirmed_dpo": "include a difficult pair only where three judges, Llama 3.3 70B among them, all preferred the"
    " chosen answer",
    "confirmedflipped_dpo": "include a difficult pair only where three judges, Llama 3.3 70B among them, all preferred"
    " the same answer, with the labels swapped where it was the rejected one",
}


def repo_id_for_arm(method: str, model_slug: str | None = None) -> str:
    """Return the Hugging Face repo id for one model and DPO method, e.g. auditdpo/qwen3-0.6b-full-dpo."""
    slug = config.MODEL_SLUG if model_slug is None else model_slug
    return f"{config.HF_ORG}/{slug}-{config.MODEL_NAMES[method]}"


def is_local(sft_source: str) -> bool:
    """Return whether the SFT source is a local path (absolute, or a folder here) rather than a Hub id."""
    return Path(sft_source).is_absolute() or Path(sft_source).is_dir()


def published_sft(sft_source: str) -> dict[str, object]:
    """Return the repo and revision publish_sft.py wrote beside a local SFT run's model/, or nothing."""
    return _read_json_if_exists(Path(sft_source).parent / "published.json") if is_local(sft_source) else {}


def hub_base_model(sft_source: str) -> str:
    """Return the card's base_model: the SFT source if it is a Hub id, else the published SFT or the base model."""
    if is_local(sft_source):
        return str(published_sft(sft_source).get("repo") or config.SFT_MODEL_REPO or config.BASE_MODEL)
    return sft_source


def arm_model_card(manifest: dict[str, object], val_metrics: dict[str, object], repo_id: str) -> str:
    """Return a Hugging Face model card with dataset pins, DPO hyperparameters, and headline validation metrics."""
    source = str(manifest.get("sft_source", config.BASE_MODEL))
    published = published_sft(source)
    base = published.get("repo") or source
    sft_rev = published.get("revision") or manifest.get("sft_revision") or "local"
    ds_repo = manifest.get("dataset_repo", "auditdpo/train")
    ds_rev = manifest.get("dataset_revision", "")
    method = manifest.get("method", "")
    return f"""---
license: apache-2.0
base_model: {hub_base_model(source)}
datasets:
- {ds_repo}
tags:
- dpo
- qwen3
- audit-dpo
---
# {repo_id}

DPO checkpoint (`{method}`) of https://github.com/IvanDobrovolsky/audit_dpo.

| Field | Value |
|---|---|
| SFT checkpoint | `{base}` @ `{sft_rev}` |
| Dataset | `{ds_repo}` (`{method}`) @ `{ds_rev}` |
| Training pairs | {manifest.get("n_train")} |
| Beta / LR / Effective batch | {manifest.get("beta")} / {manifest.get("lr")} / {manifest.get("effective_batch_size")} |
| Seed | {manifest.get("seed")} |
| Mean train DPO loss | {manifest.get("train_loss")} |
| Val DPO loss | {val_metrics.get("mean_dpo_loss")} |
| Val reward accuracy | {val_metrics.get("reward_accuracy")} |
| Val length-norm accuracy | {val_metrics.get("length_norm_accuracy")} |
| Val chosen perplexity | {val_metrics.get("chosen_perplexity")} |
| Val chosen drop rate | {val_metrics.get("chosen_drop_rate")} |
| Val verbosity accuracy gap | {val_metrics.get("verbosity_accuracy_gap")} |

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("{repo_id}")
model = AutoModelForCausalLM.from_pretrained("{repo_id}", torch_dtype="auto")
```
""" + llama_notice(method)


def llama_notice(method: str) -> str:
    """Return the card's Built with Llama notice for a set built from the judges' verdicts, or nothing."""
    if method not in BUILT_WITH_LLAMA:
        return ""
    return (
        f"\nBuilt with Llama: the pairs this model was trained on {BUILT_WITH_LLAMA[method]} ([Llama 3.3 licence]"
        f"({LLAMA_LICENCE})). A difficult pair is one of the half that Selective DPO's released Qwen2.5-7B order"
        " ranks most difficult. No Llama output is in its training text, and its weights are Qwen3's, under"
        " Apache-2.0.\n"
    )


def _read_json_if_exists(path: Path) -> dict[str, object]:
    """Read a JSON object from ``path``, or return an empty dict if it does not exist."""
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _update_checkpoint_index(out_dir: Path, key: str, entry: dict[str, object]) -> Path:
    """Record one published checkpoint revision in out/<model_slug>/checkpoints.json and return its path."""
    index_path = out_dir / config.MODEL_SLUG / "checkpoints.json"
    index = _read_json_if_exists(index_path)
    index[key] = entry
    common.write_json(index_path, index)
    return index_path


def _name_checkpoint(path: Path, repo_id: str, revision: str) -> None:
    """Name the uploaded weights in replies generated from them before they were uploaded (a failed first upload)."""
    summary = _read_json_if_exists(path)
    if summary.get("revision") is None:
        common.write_json(path, summary | {"model": repo_id, "revision": revision})


def _upload_arm_files(
    hub: HfApi, folder: Path, repo_id: str, method: str, *, weights_done: bool, has_gens: bool
) -> str:
    """Upload model weights and/or run artifacts for one DPO arm and return the latest commit oid."""
    if not weights_done:
        manifest = _read_json_if_exists(folder / "manifest.json")
        val_metrics = _read_json_if_exists(folder / "val_metrics.json")
        (folder / "model" / "README.md").write_text(arm_model_card(manifest, val_metrics, repo_id), encoding="utf-8")
        weights = hub.upload_folder(
            folder_path=str(folder / "model"),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {method} DPO checkpoint",
        )
        if has_gens:
            _name_checkpoint(folder / "gen_summary.json", repo_id, str(weights.oid))
        patterns = RUN_PATTERNS + (GEN_PATTERNS if has_gens else [])
        commit = hub.upload_folder(
            folder_path=str(folder),
            path_in_repo="run",
            allow_patterns=patterns,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {method} DPO run logs",
        )
        return str(commit.oid)
    commit = hub.upload_folder(
        folder_path=str(folder),
        path_in_repo="run",
        allow_patterns=GEN_PATTERNS,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {method} benchmark generations",
    )
    return str(commit.oid)


def publish_arm(method: str, seed: int, folder: Path, *, out_dir: Path | None = None) -> tuple[str, str]:
    """Upload one finished DPO arm's weights and run logs (idempotent across post-generation reruns)."""
    if not common.is_done(folder) or not (folder / "model").is_dir():
        sys.exit(f"publish_dpo: no finished DPO run at {folder}")
    repo_id = repo_id_for_arm(method)
    prev = _read_json_if_exists(folder / "published.json")
    weights_done = bool(prev.get("weights_uploaded")) and prev.get("repo") == repo_id  # a renamed repo starts over
    has_gens = (folder / "generations_done.json").exists()
    if weights_done and (not has_gens or bool(prev.get("generations_uploaded"))):
        logger.info("publish_dpo: %s already uploaded at %s@%s; skipping", method, prev["repo"], prev["revision"])
        return str(prev["repo"]), str(prev["revision"])
    hub = HfApi(token=Path(config.HF_TOKEN_FILE).read_text(encoding="utf-8").strip())
    hub.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)
    revision = _upload_arm_files(hub, folder, repo_id, method, weights_done=weights_done, has_gens=has_gens)
    record: dict[str, object] = {
        "method": method,
        "seed": seed,
        "repo": repo_id,
        "revision": revision,
        "url": f"https://huggingface.co/{repo_id}/tree/{revision}",
        "weights_uploaded": True,
        "generations_uploaded": has_gens,
    }
    common.write_json(folder / "published.json", record)
    base = config.OUT_DIR if out_dir is None else out_dir
    _update_checkpoint_index(base, f"{method}/seed{seed}", record)
    logger.info("publish_dpo: published %s seed%s -> %s@%s", method, seed, repo_id, revision)
    return repo_id, revision


def maybe_publish_arm(method: str, seed: int, folder: Path, *, out_dir: Path | None = None) -> tuple[str, str] | None:
    """Publish a finished DPO arm when HF_TOKEN_FILE is present, or log a warning and return None."""
    if not Path(config.HF_TOKEN_FILE).is_file():
        logger.warning("publish_dpo: %s not found; skipping upload for %s seed%s", config.HF_TOKEN_FILE, method, seed)
        return None
    return publish_arm(method, seed, folder, out_dir=out_dir)


def publish_sft_extras(seed: int, out_dir: Path | None = None) -> None:
    """Upload SFT benchmark generations, 2-fold held-out hardness, and checkpoints.json to the SFT repo."""
    base = config.OUT_DIR if out_dir is None else out_dir
    sft_repo = config.SFT_MODEL_REPO or f"{config.HF_ORG}/{config.MODEL_SLUG}-sft"
    hub = HfApi(token=Path(config.HF_TOKEN_FILE).read_text(encoding="utf-8").strip())
    hub.create_repo(sft_repo, repo_type="model", private=False, exist_ok=True)
    sft_dir = common.run_dir("sft", seed, out_dir)
    if (sft_dir / "generations_done.json").exists():
        commit = hub.upload_folder(
            folder_path=str(sft_dir),
            path_in_repo="run",
            allow_patterns=GEN_PATTERNS,
            repo_id=sft_repo,
            repo_type="model",
            commit_message="Upload SFT benchmark generations",
        )
        _update_checkpoint_index(
            base,
            f"sft/seed{seed}",
            {"repo": sft_repo, "revision": str(commit.oid), "generations_uploaded": True},
        )
    fold_dir = common.run_dir("hardness_2fold", seed, out_dir)
    if common.is_done(fold_dir):
        commit = hub.upload_folder(
            folder_path=str(fold_dir),
            path_in_repo="run/hardness_2fold",
            allow_patterns=HARDNESS_PATTERNS,
            repo_id=sft_repo,
            repo_type="model",
            commit_message="Upload 2-fold held-out hardness outputs",
        )
        _update_checkpoint_index(base, f"hardness_2fold/seed{seed}", {"repo": sft_repo, "revision": str(commit.oid)})
    index_path = base / config.MODEL_SLUG / "checkpoints.json"
    if index_path.is_file():
        hub.upload_file(
            path_or_fileobj=str(index_path),
            path_in_repo="run/checkpoints.json",
            repo_id=sft_repo,
            repo_type="model",
            commit_message="Update the checkpoint index",
        )
        logger.info("publish_dpo: uploaded checkpoints.json to %s/run/checkpoints.json", sft_repo)


def main() -> None:
    """Publish the finished DPO arms named after the model, or every one with the SFT repo's outputs and index."""
    if not Path(config.HF_TOKEN_FILE).is_file():
        logger.warning("publish_dpo: %s not found; skipping Hugging Face uploads", config.HF_TOKEN_FILE)
        return
    named = [arg for arg in sys.argv[1:] if arg not in config.MODELS]
    common.check_methods("publish_dpo", named)  # unnamed, the SFT repo's index would list this host's methods only
    methods = named or common.model_methods(common.load_dataset_pointer())
    for seed in config.SEEDS:
        for method in methods:
            folder = common.run_dir(method, seed)
            if common.is_done(folder):
                publish_arm(method, seed, folder)
        if not named:  # the SFT repo's index lists every arm, so only a full publish replaces it
            publish_sft_extras(seed)


if __name__ == "__main__":
    common.setup_logging()
    main()
