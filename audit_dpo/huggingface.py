"""Hugging Face datasets: download a pinned file, and publish a file under the team's organization."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from huggingface_hub import HfApi

from . import config

DATASET = "dataset"
CARD = "README.md"


def download(pin: Mapping[str, str], api: Callable[..., HfApi] = HfApi) -> Path:
    """Download a pinned dataset file to ``pin["local"]`` at its pinned revision, unless it is already there."""
    dest = config.repo_path(pin["local"])
    if dest.exists():
        return dest
    if not pin["local"].endswith("/" + pin["file"]):
        raise ValueError(f"{pin['local']} must end with /{pin['file']}: Hugging Face writes to <local_dir>/<file>")
    local_dir = dest.parents[len(pin["file"].split("/")) - 1]
    api().hf_hub_download(pin["repo"], pin["file"], repo_type=DATASET, revision=pin["revision"], local_dir=local_dir)
    return dest


def read_token() -> str:
    """Return the Hugging Face token from ``config.HF_TOKEN_FILE``; it is never printed or written."""
    path = Path(config.HF_TOKEN_FILE)
    token = path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    if not token:
        raise SystemExit(f"no Hugging Face token: provide {config.HF_TOKEN_FILE}")
    return token


def current_card(hub: HfApi, repo_id: str) -> str | None:
    """Return the text of the dataset's README.md, or None if it has none."""
    if not hub.file_exists(repo_id, CARD, repo_type=DATASET):
        return None
    return Path(hub.hf_hub_download(repo_id, CARD, repo_type=DATASET)).read_text(encoding="utf-8")


def upload(repo: str, local_file: Path, path_in_repo: str, card: str, api: Callable[..., HfApi] = HfApi) -> str:
    """Upload a file to the public dataset ``HF_ORG/repo``, creating it and its card as needed; return the commit id."""
    hub = api(token=read_token())
    repo_id = f"{config.HF_ORG}/{repo}"
    hub.create_repo(repo_id, repo_type=DATASET, private=False, exist_ok=True)
    if current_card(hub, repo_id) != card:
        hub.upload_file(
            path_or_fileobj=card.encode("utf-8"),
            path_in_repo=CARD,
            repo_id=repo_id,
            repo_type=DATASET,
            commit_message="Write the dataset card",
        )
    commit = hub.upload_file(
        path_or_fileobj=str(local_file),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type=DATASET,
        commit_message=f"Upload {path_in_repo}",
    )
    return commit.oid


def main() -> None:
    """Download every input pinned in ``config.INPUTS`` into ``data/`` (``make data``)."""
    for name, pin in config.INPUTS.items():
        present = config.repo_path(pin["local"]).exists()
        download(pin)
        print(f"[ok] {name}: {'already present' if present else 'downloaded'}")


if __name__ == "__main__":
    main()
