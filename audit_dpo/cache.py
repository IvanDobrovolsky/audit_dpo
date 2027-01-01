"""Keep a slow result in runs/cache/, keyed by its inputs, its code, the packages and the platform: JSON or tables."""

import ast
import functools
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import logging
import os
import platform
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd
from pydantic import JsonValue

import audit_dpo.config

logger = logging.getLogger(__name__)

CACHE = audit_dpo.config.RUNS_DIR / "cache"
LOADED = {path: path.stat().st_mtime_ns for path in (audit_dpo.config.REPO_ROOT / "audit_dpo").rglob("*.py")}

Tables = dict[str, pd.DataFrame]


def prefixes(name: str) -> list[str]:
    """Return a dotted name and each package it sits in: a, a.b and a.b.c for a.b.c."""
    parts = name.split(".")
    return [".".join(parts[:i]) for i in range(1, len(parts) + 1)]


def module_file(name: str) -> Path | None:
    """Return an audit_dpo module's file, or None for any other module and for a name that is no module's."""
    if name.split(".")[0] != "audit_dpo":
        return None
    base = audit_dpo.config.REPO_ROOT / name.replace(".", "/")
    return next((path for path in (base.with_suffix(".py"), base / "__init__.py") if path.is_file()), None)


def imported(name: str, path: Path) -> list[str]:
    """Return the absolute names a module's file imports, each name it imports from a module, and their packages."""
    package = name if path.name == "__init__.py" else name.rpartition(".")[0]
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            names += [module, *(f"{module}.{alias.name}" for alias in node.names)]
    return [prefix for name in names for prefix in prefixes(name)]


def sources(name: str) -> list[Path]:
    """Return the files of a module, of its packages and of every audit_dpo module these import, at any depth."""
    found: set[Path] = set()
    todo = prefixes(name)
    while todo:
        name = todo.pop()
        path = module_file(name)
        if path is not None and path not in found:
            found.add(path)
            todo += imported(name, path)
    return sorted(found)


@functools.cache
def environment() -> bytes:
    """Return the Python build, the platform and every installed package with its version."""
    packages = sorted(f"{package.name}=={package.version}" for package in importlib.metadata.distributions())
    return "\n".join([sys.version, platform.platform(), *packages]).encode()


def keyed(name: str, inputs: list[bytes], compute: Callable[[], object]) -> Path | None:
    """Return the path a computation is kept at, before its suffix, or None if its code changed since this run began."""
    code = sources(sys.modules[compute.__module__].__spec__.name)  # the module's own name, also when run as __main__
    if any(LOADED.get(path) != path.stat().st_mtime_ns for path in code):  # an edit since this run imported the code
        logger.warning("%s: its code changed while this run ran, so computed again and not kept", name)
        return None
    parts = [name.encode(), *inputs, *(path.read_bytes() for path in code), environment()]
    key = hashlib.sha256(b"".join(hashlib.sha256(part).digest() for part in parts)).hexdigest()[:20]
    return CACHE / f"{name}-{key}"


def keep(path: Path, write: Callable[[Path], None]) -> None:
    """Have write make path, as a partial file or folder renamed once whole, unless an earlier run made it."""
    if path.exists():
        logger.info("read back runs/cache/%s", path.name)
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    write(partial)
    partial.replace(path)  # the whole value or none, if the run stops while writing
    logger.info("computed and kept runs/cache/%s", path.name)


def cached(name: str, inputs: list[bytes], compute: Callable[[], JsonValue]) -> JsonValue:
    """Return compute()'s value read back from its JSON in runs/cache/, computed only if no earlier run kept it."""
    path = keyed(name, inputs, compute)
    if path is None:
        return json.loads(json.dumps(compute()))
    path = path.with_suffix(".json")
    keep(path, lambda partial: partial.write_text(json.dumps(compute()), encoding="utf-8"))
    return json.loads(path.read_text(encoding="utf-8"))


def write_tables(folder: Path, tables: Tables) -> None:
    """Write each table into a new folder as <position>-<name>.parquet, so that reading them back keeps their order."""
    folder.mkdir()
    for position, (name, table) in enumerate(tables.items()):
        table.to_parquet(folder / f"{position:03d}-{name}.parquet")


def cached_tables(name: str, inputs: list[bytes], compute: Callable[[], Tables]) -> Tables:
    """Return compute()'s tables read back from their parquet files in runs/cache/, computed only if none were kept."""
    folder = keyed(name, inputs, compute)
    if folder is None:
        return {key: pd.read_parquet(io.BytesIO(table.to_parquet())) for key, table in compute().items()}
    keep(folder, lambda partial: write_tables(partial, compute()))
    return {path.stem.partition("-")[2]: pd.read_parquet(path) for path in sorted(folder.glob("*.parquet"))}
