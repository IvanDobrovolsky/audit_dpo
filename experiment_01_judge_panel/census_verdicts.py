"""Read a judge-panel run: each request's final code and verdict, recomputed from the raw text, and the pair table."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
import openrouter
from audit_dpo.hashing import JSON, file_sha256, iter_jsonl
from build_requests import ORDERS

C, R, X = "C", "R", "X"  # prefers UF-chosen, prefers UF-rejected, missing or invalid
REVERSED, CONFIRMED, CONTESTED, MISSING = "Reversed", "Confirmed", "Contested", "Missing"
CLASSES = (REVERSED, CONFIRMED, CONTESTED, MISSING)
JUDGES = tuple(config.JUDGES)
VERDICT_COLUMNS = [f"v_{j}_{o}" for j in JUDGES for o in ORDERS]
NOT_SENT = "NOT_SENT"
FINAL_CODES = (*openrouter.CODES, NOT_SENT)


def final_code_and_letter(record: dict[str, JSON]) -> tuple[str, str | None]:
    """Return a final record's code and letter; for an answer, both come from the raw text by the one verdict rule."""
    if record["code"] not in (openrouter.VALID, openrouter.INVALID):
        return record["code"], None
    letter = openrouter.verdict_from_text(record.get("text"))
    return (openrouter.VALID if letter else openrouter.INVALID), letter


def read_final_records(run_dir: Path) -> dict[str, tuple[str, str | None]]:
    """Return each request's last final (code, letter) in ``raw.jsonl``, as ``final_code_and_letter`` codes it."""
    path = run_dir / "raw.jsonl"
    records = iter_jsonl(path) if path.exists() else ()
    return {r["request_key"]: final_code_and_letter(r) for r in records if r["final"]}


def open_request_count(run_dir: Path) -> int:
    """Return how many requests of a run, of any prompt, have no last final record that is VALID, INVALID or REJECTED."""
    finals = read_final_records(run_dir)
    keys = [r["request_key"] for r in iter_jsonl(run_dir / "requests.jsonl")]
    return sum(finals.get(k, (NOT_SENT,))[0] not in openrouter.DONE for k in keys)


def check_census_build(run_dir: Path) -> None:
    """Raise ValueError unless the folder is a built census whose requests.jsonl matches its manifest."""
    path, requests = run_dir / "manifest.json", run_dir / "requests.jsonl"
    m = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    built = isinstance(m, dict) and m.get("kind") == "census" and requests.exists()
    if not built or m.get("requests_sha256") != file_sha256(requests):
        raise ValueError(f"{run_dir} is not a built census run whose requests.jsonl matches its manifest.json")


def load_items(run_dir: Path) -> pd.DataFrame:
    """Return the run's ``items.csv`` with item_key, prompt_id and part as strings."""
    return pd.read_csv(run_dir / "items.csv", dtype={"item_key": str, "prompt_id": str, "part": str})


def load_requests(run_dir: Path, prompt: str = "main") -> pd.DataFrame:
    """Return one prompt's requests with each one's final ``code`` and verdict code ``v`` (C, R or X)."""
    finals = read_final_records(run_dir)
    rows = list(iter_jsonl(run_dir / "requests.jsonl"))
    req = pd.DataFrame.from_records(rows, columns=["request_key", "item_key", "judge", "order", "prompt"])
    if not set(finals) <= set(req.request_key):
        raise ValueError("raw.jsonl has request keys that are not in requests.jsonl")
    req = req[req.prompt == prompt].reset_index(drop=True)
    code_letter = [finals.get(k, (NOT_SENT, None)) for k in req.request_key]
    req["code"] = [code for code, _ in code_letter]
    letter = np.array([lt or "" for _, lt in code_letter], dtype=object)
    req["v"] = np.where(letter == "", X, np.where(letter == np.where(req.order == "o1", "A", "B"), C, R))
    return req


def pair_table(items: pd.DataFrame, requests: pd.DataFrame) -> pd.DataFrame:
    """Return one row per item: its item columns, the six verdict codes, ``n_valid``, ``f`` and ``cls``."""
    uncovered = ValueError("requests.jsonl does not cover every item x judge x order exactly once")
    if requests.duplicated(["item_key", "judge", "order"]).any() or len(requests) != len(items) * len(VERDICT_COLUMNS):
        raise uncovered
    col = "v_" + requests.judge + "_" + requests.order
    wide = requests.assign(col=col).pivot(index="item_key", columns="col", values="v")
    wide = wide.reindex(index=items.item_key, columns=VERDICT_COLUMNS)
    if wide.isna().any().any():
        raise uncovered
    n_r, n_c, k = (wide == R).sum(axis=1).to_numpy(), (wide == C).sum(axis=1).to_numpy(), len(VERDICT_COLUMNS)
    out = pd.concat([items.reset_index(drop=True), wide.reset_index(drop=True).rename_axis(columns=None)], axis=1)
    out["n_valid"] = n_r + n_c
    out["f"] = np.where(n_r + n_c > 0, n_r / np.maximum(n_r + n_c, 1), 0.5)
    out["cls"] = np.select([n_r + n_c < k, n_r == k, n_c == k], [MISSING, REVERSED, CONFIRMED], CONTESTED)
    return out


def load_pairs(run_dir: Path, prompt: str = "main") -> pd.DataFrame:
    """Return the per-pair verdict table of a run, as ``pair_table``."""
    return pair_table(load_items(run_dir), load_requests(run_dir, prompt))
