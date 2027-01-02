"""Save a run's checkpoint every SAVE_MINUTES, copy each to the Hub if COPY_CHECKPOINTS, and fetch it on a new host."""

import concurrent.futures
import datetime
import json
import logging
import shutil
import time
from pathlib import Path

import common
import config
from huggingface_hub import HfApi, snapshot_download
from transformers import TrainerCallback

logger = logging.getLogger(__name__)

# One folder per run, <method>/seed<seed>, each copy replacing it; kept until the team deletes the repo, so a host lost
# before the laptop's copy of a run's published.json resumes that run near its end, not from its start.
REPO = f"{config.HF_ORG}/{config.MODEL_SLUG}-checkpoints"
STORED = "stored.json"  # in the run's folder: the step copied last, which the laptop logs from its 5-minute copies


def token() -> str:
    """Return the host's Hugging Face token."""
    return Path(config.HF_TOKEN_FILE).read_text(encoding="utf-8").strip()


def run_name(folder: Path) -> str:
    """Return a run's folder in REPO: out/<model>/<method>/seed<seed> gives <method>/seed<seed>."""
    return f"{folder.parent.name}/{folder.name}"


def copy(checkpoint: Path, folder: Path) -> None:
    """Replace the run's folder in REPO with a checkpoint in one commit, drop the replaced files, record the step."""
    hub = HfApi(token=token())
    hub.create_repo(REPO, private=False, exist_ok=True)  # private repos share the organization's 100 GB of free storage
    message = f"{run_name(folder)} {checkpoint.name}"
    hub.upload_folder(
        repo_id=REPO,
        folder_path=str(checkpoint),
        path_in_repo=run_name(folder),
        delete_patterns="*",
        commit_message=message,
    )
    hub.super_squash_history(repo_id=REPO)  # the replaced checkpoint's files leave the Hub's storage
    copied = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    common.write_json(
        folder / STORED, {"repo": REPO, "step": int(checkpoint.name.split("-")[-1]), "copied_utc": copied}
    )
    logger.info("store: copied %s of %s to %s", checkpoint.name, run_name(folder), REPO)


def report(copying: concurrent.futures.Future[None]) -> None:
    """Log a copy that failed; the run goes on, and its next checkpoint is copied in its place."""
    if error := copying.exception():
        logger.warning("store: a checkpoint was not copied off the host: %s: %s", type(error).__name__, error)


class CheckpointStore(TrainerCallback):
    """Ask for a checkpoint every SAVE_MINUTES and, if COPY_CHECKPOINTS, copy each one saved to REPO, one at a time."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.saved = time.monotonic()
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.copying: concurrent.futures.Future[None] | None = None

    def on_step_end(self, args: object, state: object, control: object, **kwargs: object) -> None:
        """Ask for a checkpoint once SAVE_MINUTES have passed since the last one."""
        if time.monotonic() - self.saved >= config.SAVE_MINUTES * 60:
            control.should_save = True

    def on_save(self, args: object, state: object, control: object, **kwargs: object) -> None:
        """Copy the checkpoint just saved if COPY_CHECKPOINTS, unless the last copy still runs: then the next one is."""
        self.saved = time.monotonic()
        if not config.COPY_CHECKPOINTS:
            return
        if self.copying is not None and not self.copying.done():
            logger.warning("store: checkpoint-%s stays on the host only: the copy before it runs", state.global_step)
            return
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        self.copying = self.pool.submit(copy, checkpoint, self.folder)
        self.copying.add_done_callback(report)

    def on_train_end(self, args: object, state: object, control: object, **kwargs: object) -> None:
        """Wait for the last copy, so the run's checkpoints are deleted only after it."""
        self.pool.shutdown(wait=True)


def held(folder: Path) -> bool:
    """Return whether REPO holds a checkpoint of the run."""
    hub = HfApi(token=token())
    return hub.repo_exists(REPO) and any(name.startswith(f"{run_name(folder)}/") for name in hub.list_repo_files(REPO))


def fetch(folder: Path) -> None:
    """Download the run's checkpoint from REPO into trainer_tmp/, unless the host has a whole one: it resumes from it."""
    tmp = folder / "trainer_tmp"
    if common.whole_checkpoints(tmp) or not held(folder):
        return
    staging = tmp / "fetching"
    shutil.rmtree(staging, ignore_errors=True)  # a stopped download's
    snapshot_download(REPO, allow_patterns=f"{run_name(folder)}/*", local_dir=staging, token=token())
    step = json.loads((staging / run_name(folder) / "trainer_state.json").read_text(encoding="utf-8"))["global_step"]
    (staging / run_name(folder)).rename(tmp / f"checkpoint-{step}")
    shutil.rmtree(staging)
    logger.info("store: fetched checkpoint-%s of %s from %s", step, run_name(folder), REPO)


def callbacks(folder: Path) -> list[TrainerCallback]:
    """Return a run's callbacks: its log and, with SAVE_MINUTES, its timed saves, after fetching the last copy."""
    found = [common.JsonlLogCallback(folder / "train_log.jsonl")]
    if config.SAVE_MINUTES:
        fetch(folder)
        found.append(CheckpointStore(folder))
    return found
