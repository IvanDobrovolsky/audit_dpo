"""The git state and the environment a run manifest records."""

from __future__ import annotations

import os
import platform
import subprocess
from collections.abc import Sequence
from typing import TypedDict

import numpy as np
import pandas as pd

from . import constants


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=constants.REPO_ROOT, capture_output=True, text=True, check=True).stdout


class GitState(TypedDict):
    """The repo's git state for a run manifest.

    Attributes:
        dirty: Whether tracked files differ from the commit; untracked files are ignored.
        code_uncommitted: Code files that are untracked, only staged, or differ from the commit.
        code_blobs: Each committed code file's blob id in the commit.
    """

    commit: str | None
    dirty: bool | None
    code_uncommitted: list[str] | None
    code_blobs: dict[str, str]


def git_state(code_files: Sequence[str] = ()) -> GitState:
    """Return the git state for the given code files; fields are None or empty when git is unavailable."""
    try:
        commit = _git("rev-parse", "HEAD").strip()
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no").strip())
        blobs, changed = {}, set()
        if code_files:
            for line in _git("ls-tree", "HEAD", "--", *code_files).splitlines():
                meta, path = line.split("\t", 1)
                blobs[path] = meta.split()[2]
            changed = set(_git("diff", "--name-only", "HEAD", "--", *code_files).split())
        uncommitted = [p for p in code_files if p not in blobs or p in changed]
        return {"commit": commit, "dirty": dirty, "code_uncommitted": uncommitted, "code_blobs": blobs}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None, "code_uncommitted": None, "code_blobs": {}}


def environment() -> dict[str, str | int | None]:
    """Return the machine, OS and Python, pandas and NumPy versions for a run manifest."""
    return {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
