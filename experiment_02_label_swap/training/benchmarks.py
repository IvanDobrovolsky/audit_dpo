"""Load the pinned benchmark prompts and cut each generated reply at its stop token (no torch)."""

import json
import urllib.request
from pathlib import Path

import config
import pandas as pd
from huggingface_hub import hf_hub_download

EXPECTED = {"alpaca_eval": 805, "arena_hard": 500, "mt_bench": 80}


def alpaca_eval_items(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Return AlpacaEval 2.0 instructions as single-turn items."""
    return [
        {
            "benchmark": "alpaca_eval",
            "prompt_id": f"alpaca_{i:04d}",
            "category": row["dataset"],
            "turns": [row["instruction"]],
        }
        for i, row in enumerate(rows)
    ]


def arena_hard_items(table: pd.DataFrame) -> list[dict[str, object]]:
    """Return Arena-Hard-Auto v0.1 questions as items keyed by their question_id."""
    return [
        {
            "benchmark": "arena_hard",
            "prompt_id": str(row.question_id),
            "category": str(row.cluster),
            "turns": [str(turn["content"]) for turn in row.turns],
        }
        for row in table.itertuples()
    ]


def mt_bench_items(lines: list[str]) -> list[dict[str, object]]:
    """Return FastChat's MT-Bench questions (question_id 81-160, two turns each) as items."""
    questions = [json.loads(line) for line in lines if line.strip()]
    return [
        {
            "benchmark": "mt_bench",
            "prompt_id": f"mt_{q['question_id']}",
            "category": q["category"],
            "turns": [str(turn) for turn in q["turns"]],
        }
        for q in questions
    ]


def load_benchmark_prompts() -> list[dict[str, object]]:
    """Download the three benchmarks at their pinned revisions and stop unless each has its known size."""
    repo, revision = config.ALPACA_EVAL
    alpaca = json.loads(
        Path(hf_hub_download(repo, "alpaca_eval.json", repo_type="dataset", revision=revision)).read_text(
            encoding="utf-8"
        )
    )
    repo, revision = config.ARENA_HARD
    arena = pd.read_parquet(
        hf_hub_download(repo, "data/train-00000-of-00001.parquet", repo_type="dataset", revision=revision)
    )
    with urllib.request.urlopen(config.MT_BENCH_QUESTIONS, timeout=60) as response:
        mt_lines = response.read().decode("utf-8").splitlines()
    items = alpaca_eval_items(alpaca) + arena_hard_items(arena) + mt_bench_items(mt_lines)
    counts = {name: sum(item["benchmark"] == name for item in items) for name in EXPECTED}
    if counts != EXPECTED:
        raise SystemExit(f"benchmarks: expected {EXPECTED} prompts, got {counts}")
    return items


def cut_at_stop(token_ids: list[int], stop_ids: set[int]) -> tuple[list[int], str]:
    """Return the reply's tokens before the first stop token, and "stop" or "length" for why it ended."""
    for i, token in enumerate(token_ids):
        if token in stop_ids:
            return token_ids[:i], "stop"
    return token_ids, "length"
