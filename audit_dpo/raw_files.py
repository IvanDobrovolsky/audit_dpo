"""Download every file pinned by a commit's raw GitHub or Hugging Face Space URL into data/raw (make data, no token)."""

import logging
from pathlib import Path

import httpx

from . import config, log

logger = logging.getLogger(__name__)


def download(http: httpx.Client, pin: config.RawPin) -> Path:
    """Download a pinned file unless it is already there, writing it whole or not at all; return its path."""
    if not pin.path.exists():
        response = http.get(pin.url)
        response.raise_for_status()
        pin.path.parent.mkdir(parents=True, exist_ok=True)
        partial = pin.path.with_name(pin.path.name + ".part")
        partial.write_bytes(response.content)
        partial.replace(pin.path)
    return pin.path


def main() -> None:
    """Download every file in ``config.RAW_INPUTS`` that is not in data/ yet, one log line per download."""
    missing = {name: pin for name, pin in config.RAW_INPUTS.items() if not pin.path.exists()}
    with httpx.Client(timeout=120, follow_redirects=True) as http:  # a Hugging Face file redirects to its store
        for name, pin in missing.items():
            logger.info("downloaded %s: %s", name, download(http, pin).relative_to(config.REPO_ROOT).as_posix())
    logger.info("%s pinned repository files in data/, %s downloaded now", len(config.RAW_INPUTS), len(missing))


if __name__ == "__main__":
    log.setup()
    main()
