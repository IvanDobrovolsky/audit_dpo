"""Source and regime ("task" or "chat") of UltraFeedback prompts, from the six raw ``openbmb/UltraFeedback`` files.

UF-binarized has no source field, so it is recovered from the raw files pinned as ``uf_raw_*`` in
``audit_dpo/constants.yaml`` (download them with ``uv run python -m audit_dpo.fetch_data``). A prompt's source is the
name of the raw file that holds its instruction text, for example ``flan`` or ``sharegpt``. "Task" prompts are the
FLAN and FalseQA sources (short, objective answers); every other source is "chat".

If an instruction appears in more than one raw file, the first file in alphabetical order wins. On the frame
(N = 60,679) every instruction is found in exactly one file: 22,154 task and 38,525 chat, and none comes from
TruthfulQA [verified 2026-11-08].
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import constants

PIN_PREFIX = "uf_raw_"  # constants.yaml input names of the raw files
TASK_SOURCES = ("false_qa", "flan")


def raw_paths() -> dict[str, Path]:
    """Return the pinned raw files as ``{source: path}``, in alphabetical order of file name.

    Raises:
        FileNotFoundError: If no raw file is pinned, or any pinned file is missing on disk.
    """
    pins = [pin for name, pin in constants.load()["inputs"].items() if name.startswith(PIN_PREFIX)]
    if not pins:
        raise FileNotFoundError(f"no '{PIN_PREFIX}*' inputs in audit_dpo/constants.yaml")
    paths = sorted((constants.repo_path(pin["local"]) for pin in pins), key=lambda p: p.name)
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} raw UltraFeedback file(s) missing; run `uv run python -m audit_dpo.fetch_data`: {missing}"
        )
    return {p.stem: p for p in paths}


def source_map(paths: dict[str, Path] | None = None) -> dict[str, str]:
    """Map each raw instruction text to its source; the first file in alphabetical order wins.

    Args:
        paths: ``{source: path}`` of the raw files to read. Defaults to ``raw_paths()``.

    Returns:
        ``{instruction: source}``.
    """
    paths = raw_paths() if paths is None else paths
    src: dict[str, str] = {}
    for name, path in sorted(paths.items(), key=lambda item: item[1].name):
        with open(path, encoding="utf-8") as fh:  # explicit UTF-8, so the read never depends on the platform default
            for line in fh:
                src.setdefault(json.loads(line)["instruction"], name)
    return src


def sources(instructions: pd.Series, paths: dict[str, Path] | None = None) -> pd.Series:
    """Return the source of each instruction, aligned with ``instructions``.

    Args:
        instructions: Prompt texts, exactly as in UF-binarized's ``prompt`` column.
        paths: ``{source: path}`` of the raw files to read. Defaults to ``raw_paths()``.

    Raises:
        ValueError: If any instruction is found in no raw file.
    """
    out = instructions.map(source_map(paths)).rename("source")
    n_missing = int(out.isna().sum())
    if n_missing:
        raise ValueError(f"{n_missing} of {len(out)} instructions are in no raw UltraFeedback file")
    return out


def regime(source: pd.Series) -> pd.Series:
    """Return "task" for the FLAN and FalseQA sources and "chat" for every other source, aligned with ``source``.

    Raises:
        ValueError: If any source is missing (NaN), so a failed lookup is never counted as "chat".
    """
    if source.isna().any():
        raise ValueError(f"{int(source.isna().sum())} of {len(source)} sources are missing")
    return pd.Series(np.where(source.isin(TASK_SOURCES), "task", "chat"), index=source.index, name="regime")
