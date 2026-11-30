"""Append-only logs of judge calls: one JSON line per attempt, read back without a line a crash tore."""

import json
import os
from pathlib import Path

import pandas as pd
from pydantic import JsonValue


def end_torn_line(path: Path) -> None:
    """End a last line a crash left without its newline, so the next answer starts a line of its own."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) != b"\n":
            f.write(b"\n")


def append(path: Path, line: dict[str, JsonValue]) -> None:
    """Append one attempt as a JSON line; the caller holds the log's lock."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


def parsed(line: str) -> dict[str, JsonValue] | None:
    """Return a logged line, or None for one a crash tore (it may even end in a closing brace)."""
    try:
        return json.loads(line) if line.endswith("}") else None
    except json.JSONDecodeError:
        return None


def read_lines(path: Path) -> list[dict[str, JsonValue]]:
    """Return a log's lines, oldest first; a line torn by a crash is skipped, so its job is sent again."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return [line for line in map(parsed, lines) if line is not None]


def done(lines: pd.DataFrame, keys: list[str]) -> set[tuple[JsonValue, ...]]:
    """Return the jobs, by their key columns, whose last line is ok or rejected."""
    last = lines.drop_duplicates(keys, keep="last")
    return set(last.loc[last.status.isin(["ok", "rejected"]), keys].itertuples(index=False, name=None))
