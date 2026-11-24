"""Results files as exact text: format them, write them, and compare them with the copies on disk."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from . import config
from .config import JSON


def as_text(obj: pd.DataFrame | JSON) -> str:
    """Return a table as CSV or a value as JSON, with floats rounded to 6 decimals so last bits never show."""
    if isinstance(obj, pd.DataFrame):
        return obj.round(6).to_csv(index=False, lineterminator="\n")
    value = json.loads(json.dumps(obj, allow_nan=False), parse_float=lambda s: round(float(s), 6))
    return json.dumps(value, indent=1, ensure_ascii=False) + "\n"


def write(files: Mapping[Path, str]) -> None:
    """Write each text to its path as UTF-8, making the folders."""
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))


def compare(files: Mapping[Path, str]) -> bool:
    """Print [same], [differs] or [missing] for each path; return whether every file holds exactly its text."""
    same = True
    for path, text in files.items():
        status = "missing" if not path.exists() else "same" if path.read_bytes() == text.encode("utf-8") else "differs"
        print(f"[{status}] {path.relative_to(config.REPO_ROOT)}")
        same = same and status == "same"
    return same
