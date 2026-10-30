"""Download the pinned public inputs into ``data/`` and check their SHA-256 (no API keys needed).

Usage (from the repo root):  make data

Pins come from the ``inputs`` block of ``dpoaudit/constants.yaml``. A file that is already present with the right hash
is not downloaded again. The gated Llama tokenizer is not fetched; the tests that need it are skipped.
"""

from __future__ import annotations

import shutil
import sys
import urllib.request

from huggingface_hub import hf_hub_download

from dpoaudit import constants
from dpoaudit.hashspec import file_sha256


def fetch(name: str, pin: dict) -> None:
    dest = constants.repo_path(pin["local"])
    if dest.exists() and file_sha256(dest) == pin["sha256"]:
        print(f"[ok] {name}: already present")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if "revision" in pin:  # Hugging Face dataset file; lands at local_dir/<file> = pin["local"]
            local_dir = dest.parents[len(pin["file"].split("/")) - 1]
            hf_hub_download(
                pin["repo"], pin["file"], repo_type="dataset", revision=pin["revision"], local_dir=local_dir
            )
        else:  # GitHub file at a pinned commit
            url = f"https://raw.githubusercontent.com/{pin['repo']}/{pin['commit']}/{pin['file']}"
            with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
        if file_sha256(dest) != pin["sha256"]:
            sys.exit(f"[FAIL] {name}: SHA-256 does not match the pin in dpoaudit/constants.yaml")
        print(f"[ok] {name}: downloaded")
    if "local_fallback" in pin:  # the Experiment 1 scripts read the selector from this path
        fallback = constants.repo_path(pin["local_fallback"])
        if not (fallback.exists() and file_sha256(fallback) == pin["sha256"]):
            shutil.copyfile(dest, fallback)


def main() -> None:
    for name, pin in constants.load()["inputs"].items():
        fetch(name, pin)


if __name__ == "__main__":
    main()
