"""Input checks and run records shared by the experiment scripts."""

from __future__ import annotations

import os
import platform
import subprocess
from collections.abc import Sequence
from typing import TypedDict

from . import constants, frame
from .hashspec import JSON, file_sha256, git_blob_sha1


def resolve_selector() -> dict[str, str | bool]:
    """Check the Selective DPO learning-order file (the pinned path, else the local copy) against its pin.

    Raises:
        AssertionError: If the file's SHA-256 differs from the pin.
    """
    sel = constants.load()["inputs"]["selector"]
    p = constants.repo_path(sel["local"])
    if p.exists():
        choice, path = "repo-pinned file (GitHub raw at the pinned commit)", p
    else:
        choice, path = "local fallback copy", constants.repo_path(sel["local_fallback"])
    sha = file_sha256(path)
    if sha != sel["sha256"]:
        raise AssertionError(f"selector sha256 {sha} != pin {sel['sha256']}")
    blob = git_blob_sha1(path)
    return {
        "choice": choice,
        "path": str(path.relative_to(constants.REPO_ROOT)),
        "sha256": sha,
        "git_blob_sha1": blob,
        "git_blob_sha1_matches_pinned_tree": blob == sel["git_blob_sha1"],
        "source": f"https://github.com/{sel['repo']}/blob/{sel['commit']}/{sel['file']}",
    }


def verify_input(name: str) -> dict[str, str | bool | None]:
    """Check one input listed under ``inputs`` in ``constants.yaml`` against its SHA-256 pin.

    Raises:
        AssertionError: If the file's SHA-256 differs from the pin.
    """
    spec = constants.load()["inputs"][name]
    p = constants.repo_path(spec["local"])
    sha = file_sha256(p)
    if sha != spec["sha256"]:
        raise AssertionError(f"{name}: sha256 {sha} != pin {spec['sha256']}")
    return {
        "repo": spec["repo"],
        "revision": spec.get("revision", spec.get("commit")),
        "path": spec["local"],
        "sha256": sha,
        "matches_pin": True,
    }


_verify_input = verify_input  # Experiment 3's build_subsets.py imports this name


def load_frame() -> tuple[frame.FrameResult, dict[str, JSON]]:
    """Build the UltraFeedback frame from the verified pinned inputs.

    Returns:
        The frame and ``{"inputs", "selector", "frame_checks"}`` for a run manifest.
    """
    info: dict[str, JSON] = {"inputs": {"uf_binarized": verify_input("uf_binarized")}, "selector": resolve_selector()}
    uf = frame.load_uf(constants.repo_path(constants.load()["inputs"]["uf_binarized"]["local"]))
    fr = frame.build_frame(uf, frame.load_selector(constants.repo_path(info["selector"]["path"])))
    info["frame_checks"] = fr.checks
    return fr, info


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
    import numpy as np
    import pandas as pd

    return {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
