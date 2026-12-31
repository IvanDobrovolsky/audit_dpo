"""Write the reference log-prob cache: from Full DPO's published per-pair losses, or, with none, from the SFT model."""

import json
import logging
import sys
from pathlib import Path

import common
import config
import pair_dpo
import pandas as pd
import publish_dpo
import torch
from datasets import DatasetDict, load_dataset
from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)

SPLITS = {"train": "train", "validation": "val"}  # each dataset split and its cache file and losses' name


def check_gpu() -> None:
    """Stop unless this host has the GPU type the model's published DPO runs trained on."""
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if gpu != config.DPO_GPU:
        raise SystemExit(f"ref_cache: this host has {gpu}; {config.MODEL_SLUG}'s DPO runs trained on {config.DPO_GPU}")


def seed_cache(folder: Path, full: DatasetDict, seed: int) -> None:
    """Write the cache from Full DPO's published per-pair losses, then source.json, which marks it complete."""
    repo = publish_dpo.repo_id_for_arm(config.HARDNESS_METHOD)
    revision = config.DPO_MODEL_REVISIONS[config.HARDNESS_METHOD]
    run = json.loads(Path(hf_hub_download(repo, "run/manifest.json", revision=revision)).read_text(encoding="utf-8"))
    sft = (run["sft_source"], run["sft_revision"])
    if sft != common.sft_model_source(seed):  # reference log-probs are the SFT model's, so they must share it
        raise SystemExit(f"ref_cache: {repo}@{revision} trained from {sft}, not {common.sft_model_source(seed)}")
    for split, name in SPLITS.items():
        path = folder / f"{name}.parquet"
        path.unlink(missing_ok=True)  # a stopped attempt's file
        losses = pd.read_parquet(hf_hub_download(repo, f"run/pair_losses_{name}.parquet", revision=revision))
        pair_dpo.save_ref_logps_cache(path, full[split], losses)
    source = {"repo": repo, "revision": revision, "sft_source": sft[0], "sft_revision": sft[1]}
    common.write_json(folder / "source.json", source)


def compute_cache(folder: Path, full: DatasetDict, seed: int) -> None:
    """Write the cache from the SFT model's log-probs, computed as Full DPO computes them without one, then source.json."""
    sft = common.sft_model_source(seed)
    common.set_deterministic(seed)
    tokenizer = common.load_tokenizer(*sft)
    model = common.load_model(*sft, fp32_weights=True)
    reference = common.load_model(*sft, fp32_weights=True)  # as Full DPO loads its policy and reference without one
    args = pair_dpo.build_dpo_config(str(folder / "trainer_tmp"), seed)
    trainer = pair_dpo.build_dpo_trainer(model, reference, tokenizer, full["train"], full["validation"], args, [])
    trainer.get_train_dataloader()  # each computes its split's reference log-probs, as TRL does before training
    trainer.get_eval_dataloader()
    tables = {"train": trainer.reference_table("train"), "validation": trainer.reference_table("eval")}
    for split, name in SPLITS.items():
        path = folder / f"{name}.parquet"
        path.unlink(missing_ok=True)  # a stopped attempt's file
        pair_dpo.save_ref_logps_cache(path, full[split], tables[split])
    published = common.run_dir("sft", seed) / "published.json"  # publish_sft.py's record, unless SFT came pinned
    record = (
        json.loads(published.read_text(encoding="utf-8")) if published.is_file() else dict(repo=sft[0], revision=sft[1])
    )
    source = {"repo": record["repo"], "revision": record["revision"], "sft_source": sft[0], "sft_revision": sft[1]}
    common.write_json(folder / "source.json", source)


def main() -> None:
    """Write out/<model>/ref_logps_fp32/seed<seed>/, then stop unless it covers every pair of each method to train."""
    seeded = config.HARDNESS_METHOD in config.DPO_MODEL_REVISIONS  # from the published Full DPO run, on its GPU type
    if seeded:
        check_gpu()
    named = [arg for arg in sys.argv[1:] if arg not in config.MODELS]
    common.check_methods("ref_cache", named)
    pointer = common.load_dataset_pointer()
    repo, revision = str(pointer["repo"]), str(pointer["revision"])
    full = load_dataset(repo, config.HARDNESS_METHOD, revision=revision)
    methods = {
        method: load_dataset(repo, method, revision=revision) for method in named or common.model_methods(pointer)
    }
    for seed in config.SEEDS:
        folder = common.run_dir(pair_dpo.REF_CACHE, seed)
        ran_here = common.is_done(common.run_dir(config.HARDNESS_METHOD, seed))  # its own run wrote the cache
        if not ran_here and not (folder / "source.json").is_file():
            (seed_cache if seeded else compute_cache)(folder, full, seed)
        for split, name in SPLITS.items():
            for method, ds in methods.items():
                if pair_dpo.lookup_cached_ref_logps(folder / f"{name}.parquet", ds[split]) is None:
                    raise SystemExit(f"ref_cache: {folder / name}.parquet lacks {method}'s {split} pairs; not training")


if __name__ == "__main__":
    common.setup_logging()
    main()
