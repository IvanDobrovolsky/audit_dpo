"""Download every pinned input into data/ (make data, no token), and publish files under the team's Hugging Face org."""

from collections.abc import Mapping
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from . import config


def download(pin: Mapping[str, str]) -> Path:
    """Download a pinned dataset file into ``config.pin_dir(pin)`` unless it is already there; return its path."""
    path = config.pin_dir(pin) / pin["file"]
    if not path.exists():
        HfApi().hf_hub_download(
            pin["repo"], pin["file"], repo_type="dataset", revision=pin["revision"], local_dir=config.pin_dir(pin)
        )
    return path


def upload(repo: str, files: Mapping[str, str]) -> str:
    """Upload texts ``{path in repo: text}`` in one commit to the public dataset HF_ORG/repo; return the commit id."""
    hub = HfApi(token=Path(config.HF_TOKEN_FILE).read_text(encoding="utf-8").strip())
    repo_id = f"{config.HF_ORG}/{repo}"
    hub.create_repo(repo_id, repo_type="dataset", private=False, exist_ok=True)
    added = [CommitOperationAdd(path, text.encode("utf-8")) for path, text in files.items()]
    return hub.create_commit(repo_id, added, commit_message=f"Upload {', '.join(files)}", repo_type="dataset").oid


def main() -> None:
    """Download every input pinned in ``config.INPUTS``."""
    for name, pin in config.INPUTS.items():
        print(f"[ok] {name}: {download(pin).relative_to(config.REPO_ROOT)}")


if __name__ == "__main__":
    main()
