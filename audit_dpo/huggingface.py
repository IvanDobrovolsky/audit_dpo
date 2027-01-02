"""Download every pinned input into data/ (make data, no token), and publish files and tables under the team's org."""

import io
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, snapshot_download

from . import config, log

logger = logging.getLogger(__name__)


def download(pin: config.Pin) -> Path:
    """Download a pinned dataset file into ``pin.folder`` unless it is already there; return its path."""
    if not pin.path.exists():
        HfApi().hf_hub_download(pin.repo, pin.file, repo_type="dataset", revision=pin.revision, local_dir=pin.folder)
    return pin.path


def download_revision(pin: config.Revision) -> Path:
    """Download a whole pinned dataset revision into ``pin.folder`` unless it is already there; return the folder."""
    if not pin.folder.exists():  # a stopped download stays in .part and resumes there; only a whole one is renamed
        partial = pin.folder.with_name(pin.folder.name + ".part")
        snapshot_download(pin.repo, repo_type="dataset", revision=pin.revision, local_dir=partial)
        partial.replace(pin.folder)
    return pin.folder


def model_file(repo: str, path: str, revision: str) -> str:
    """Return a text file of a public model repo at a commit, downloaded once into data/hf/models/; no token is sent."""
    folder = config.REPO_ROOT / "data" / "hf" / "models" / repo / revision
    if not (folder / path).exists():
        HfApi(token=False).hf_hub_download(repo, path, revision=revision, local_dir=folder)
    return (folder / path).read_text(encoding="utf-8")


def download_raw(http: httpx.Client, pin: config.RawPin) -> Path:
    """Download a file pinned by a commit's raw GitHub or Space URL unless it is there, whole or not at all."""
    if not pin.path.exists():
        response = http.get(pin.url)
        response.raise_for_status()
        pin.path.parent.mkdir(parents=True, exist_ok=True)
        partial = pin.path.with_name(pin.path.name + ".part")
        partial.write_bytes(response.content)
        partial.replace(pin.path)
    return pin.path


def check_no_account_id(files: Mapping[str, bytes]) -> None:
    """Stop before a public upload if a file holds an API key, the OpenRouter user id or an OpenAI org or project id."""
    found = (Path(name) for name in (config.OPENROUTER_KEY_FILE, config.OPENAI_KEY_FILE))
    keys = [key for path in found if path.is_file() and (key := path.read_bytes().strip())]  # compared, never shown
    # OpenRouter's in quoted or escaped JSON, even cut, and any id of full length; not a reply's 'user_id' => $user_id
    ids = rb"""user_id\\*["']\s*:\s*\\*["']user_|(?:user_|org-|proj_)[A-Za-z0-9]{20,}"""
    leaked = [path for path, data in files.items() if re.search(ids, data) or any(key in data for key in keys)]
    if leaked:
        raise SystemExit(f"publish: an API key or account id in {leaked}; remove it before publishing")


def upload(repo: str, files: Mapping[str, str | bytes], delete: Sequence[str] = (), parent: str | None = None) -> str:
    """Upload ``{path in repo: text or bytes}`` and delete ``delete`` in one commit, onto ``parent`` if given."""
    data = {path: x.encode("utf-8") if isinstance(x, str) else x for path, x in files.items()}
    check_no_account_id(data)
    path = Path(config.HF_TOKEN_FILE)
    token = path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    if not token:
        raise SystemExit(f"publish: no Hugging Face write token in {path}; publishing needs one there")
    hub = HfApi(token=token)
    repo_id = f"{config.HF_ORG}/{repo}"
    changes = [CommitOperationAdd(path, x) for path, x in data.items()]
    changes += [CommitOperationDelete(folder, is_folder=True) for folder in delete]
    message = f"Upload {', '.join(files)}" + "".join(f"; delete {folder}" for folder in delete)
    try:
        hub.create_repo(repo_id, repo_type="dataset", private=False, exist_ok=True)
        # with parent_commit the Hub refuses the commit if another one came since, so a newer revision is never undone
        commit = hub.create_commit(
            repo_id, changes, commit_message=message, repo_type="dataset", parent_commit=parent
        ).oid
    except OSError as error:  # requests' errors, the Hub's HTTP errors included, are OSErrors
        hint = f"; it must still be at the pinned {parent[:7]}: pull main, then make data" if parent else ""
        raise SystemExit(f"publish: {repo_id} not updated, nothing was committed: {error}{hint}") from None
    logger.info("published %s at commit %s", repo_id, commit)
    return commit


def parquet(table: pd.DataFrame, schema: pa.Schema | None = None) -> bytes:
    """Return a table as Parquet bytes, in the schema's columns and types if one is given (another type raises)."""
    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(table, schema=schema, preserve_index=False), buffer)
    return buffer.getvalue()


def markdown_table(rows: pd.DataFrame) -> str:
    """Return a table as GitHub markdown, for a dataset card."""
    lines = [list(rows.columns), ["---"] * len(rows.columns), *rows.astype(str).to_numpy().tolist()]
    return "\n".join("| " + " | ".join(cells) + " |" for cells in lines)


def fetch(name: str, get: Callable[[], Path]) -> None:
    """Download one pinned input and log where it went; stop with one line if it cannot be downloaded."""
    try:
        path = get()
    except (OSError, httpx.HTTPError) as error:  # no network, a moved file, or an HTTP error
        raise SystemExit(
            f"data: could not download {name} ({type(error).__name__}); check the network and run make data again"
        ) from None
    logger.info("downloaded %s: %s", name, path.relative_to(config.REPO_ROOT).as_posix())


def main() -> None:
    """Download every input in ``config.INPUTS``, ``RAW_INPUTS`` and ``REVISIONS`` not in data/ yet, one log line each."""
    missing = {name: pin for name, pin in config.INPUTS.items() if not pin.path.exists()}
    for name, pin in missing.items():
        fetch(name, partial(download, pin))
    missing_raw = {name: pin for name, pin in config.RAW_INPUTS.items() if not pin.path.exists()}
    with httpx.Client(timeout=120, follow_redirects=True) as http:  # a Space file redirects to its store
        for name, pin in missing_raw.items():
            fetch(name, partial(download_raw, http, pin))
    missing_revisions = {name: pin for name, pin in config.REVISIONS.items() if not pin.folder.exists()}
    for name, pin in missing_revisions.items():
        fetch(name, partial(download_revision, pin))
    total = len(config.INPUTS) + len(config.RAW_INPUTS) + len(config.REVISIONS)
    downloaded = len(missing) + len(missing_raw) + len(missing_revisions)
    logger.info("%s pinned inputs in data/, %s downloaded now", total, downloaded)


if __name__ == "__main__":
    log.setup()
    main()
