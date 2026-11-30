"""Fast end-to-end smoke test for SFT, DPO per-pair loss logging, and 2-fold hardness scoring (CPU or GPU)."""

import json
import logging
import shutil
from pathlib import Path

import common
import config
import dpo
import pandas as pd
import sft
import two_fold_hardness
from datasets import Dataset, load_dataset

logger = logging.getLogger(__name__)

SMOKE_OUT = config.OUT_DIR / "_smoke"
N_SFT_TRAIN = 8
N_SFT_EVAL = 4
N_DPO_TRAIN = 16
N_DPO_EVAL = 8


def _verify_pair_table(path: Path, expected_ids: set[str]) -> None:
    """Assert that a per-pair Parquet file exists, has finite losses, and matches expected prompt_ids."""
    table = pd.read_parquet(path)
    if len(table) != len(expected_ids):
        raise AssertionError(f"{path}: expected {len(expected_ids)} rows, got {len(table)}")
    if set(table["prompt_id"]) != expected_ids:
        raise AssertionError(f"{path}: prompt_id mismatch")
    if not table["dpo_loss"].notna().all() or (table["dpo_loss"] < 0).any():
        raise AssertionError(f"{path}: invalid dpo_loss values")


def _synthetic_sft_splits() -> tuple[Dataset, Dataset]:
    """Return tiny conversational splits so the smoke test runs in seconds without downloading UltraChat."""
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"Give one short fact about number {i}."},
                {"role": "assistant", "content": f"Number {i} is an integer greater than {i - 1}."},
            ]
        }
        for i in range(N_SFT_TRAIN + N_SFT_EVAL)
    ]
    return Dataset.from_list(rows[:N_SFT_TRAIN]), Dataset.from_list(rows[N_SFT_TRAIN:])


def _check_resume_keeps_every_pair(seed: int, train: Dataset, val: Dataset, repo: str, revision: str) -> None:
    """Train with checkpoints, drop the last one, rerun, and check the resumed run still has every pair once."""
    kwargs = {"dataset_repo": repo, "dataset_revision": revision, "out_dir": SMOKE_OUT, "batch_size": 2}
    kwargs |= {"grad_accum": 1, "eval_steps": 0, "logging_steps": 1, "use_wandb": False, "publish": False}
    keep = common.cleanup_checkpoints
    common.cleanup_checkpoints = lambda folder: None
    try:
        folder = dpo.run_dpo_arm("resume_check", seed, train, val, save_steps=3, **kwargs)
    finally:
        common.cleanup_checkpoints = keep
    checkpoints = sorted((folder / "trainer_tmp").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if len(checkpoints) < 2:
        raise AssertionError(f"smoke_test: expected 2 rolling checkpoints, got {checkpoints}")
    shutil.rmtree(checkpoints[-1])
    for name in ("done.json", "pair_losses_train.parquet"):
        (folder / name).unlink()
    dpo.run_dpo_arm("resume_check", seed, train, val, save_steps=3, **kwargs)
    _verify_pair_table(folder / "pair_losses_train.parquet", set(train["prompt_id"]))


def main() -> None:
    """Run tiny SFT, DPO, and 2-fold hardness passes into out/_smoke and verify every output artifact."""
    if SMOKE_OUT.exists():
        shutil.rmtree(SMOKE_OUT)
    seed = config.SEEDS[0]
    pointer = common.load_dataset_pointer()
    repo, revision = str(pointer["repo"]), str(pointer["revision"])
    logger.info("smoke_test: loading %s/%s@%s", repo, config.HARDNESS_METHOD, revision[:7])
    ds = load_dataset(repo, config.HARDNESS_METHOD, revision=revision)
    dpo_train = ds["train"].select(range(N_DPO_TRAIN))
    dpo_val = ds["validation"].select(range(N_DPO_EVAL))
    sft_train, sft_val = _synthetic_sft_splits()

    sft_dir = sft.run_sft(
        seed,
        sft_train,
        sft_val,
        SMOKE_OUT,
        batch_size=2,
        grad_accum=1,
        eval_steps=0,
        logging_steps=1,
        packing=False,
        use_wandb=False,
    )
    if not (sft_dir / "done.json").exists() or not (sft_dir / "model").is_dir():
        raise AssertionError("smoke_test: SFT did not write model/ and done.json")

    dpo_dir = dpo.run_dpo_arm(
        config.HARDNESS_METHOD,
        seed,
        dpo_train,
        dpo_val,
        dataset_repo=repo,
        dataset_revision=revision,
        out_dir=SMOKE_OUT,
        batch_size=2,
        grad_accum=1,
        eval_steps=0,
        logging_steps=1,
        precompute_ref=True,
        use_wandb=False,
        publish=False,
    )
    _verify_pair_table(dpo_dir / "pair_losses_train.parquet", set(dpo_train["prompt_id"]))
    _verify_pair_table(dpo_dir / "pair_losses_val.parquet", set(dpo_val["prompt_id"]))
    _check_resume_keeps_every_pair(seed, dpo_train, dpo_val, repo, revision)
    val_metrics = json.loads((dpo_dir / "val_metrics.json").read_text(encoding="utf-8"))
    if val_metrics["n_pairs"] != N_DPO_EVAL or not val_metrics["kl_by_length"]:
        raise AssertionError(f"smoke_test: bad val_metrics.json: {val_metrics}")

    fold_dir = two_fold_hardness.run_two_fold_hardness(
        seed,
        dpo_train,
        dataset_repo=repo,
        dataset_revision=revision,
        out_dir=SMOKE_OUT,
        batch_size=2,
        grad_accum=1,
        precompute_ref=True,
        use_wandb=False,
    )
    _verify_pair_table(fold_dir / "pair_losses_heldout.parquet", set(dpo_train["prompt_id"]))
    logger.info("smoke_test: ALL CHECKS PASSED (SFT, DPO per-pair losses, KL-by-length, 2-fold hardness)")


if __name__ == "__main__":
    common.setup_logging()
    main()
