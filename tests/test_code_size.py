"""Every Python file of the repo, tracked or new, has at most 300 lines."""

import os
from pathlib import Path

from audit_dpo import constants

MAX_LINES = 300
SKIPPED = {".venv", "data", "runs"}


def python_files() -> list[Path]:
    """Return every .py file under the repo root, outside .venv, data, runs and hidden folders."""
    found = []
    for folder, dirs, files in os.walk(constants.REPO_ROOT):
        dirs[:] = sorted(d for d in dirs if d not in SKIPPED and not d.startswith("."))
        found += [Path(folder) / f for f in files if f.endswith(".py")]
    return found


def test_no_python_file_has_more_than_300_lines():
    files = python_files()
    long = {str(p.relative_to(constants.REPO_ROOT)): len(p.read_text(encoding="utf-8").splitlines()) for p in files}
    long = {p: n for p, n in long.items() if n > MAX_LINES}
    assert len(files) > 20 and not long, f"split these files to at most {MAX_LINES} lines: {long}"
