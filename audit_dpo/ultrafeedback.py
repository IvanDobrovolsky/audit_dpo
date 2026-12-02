"""Load the UltraFeedback pairs ranked by Selective DPO's learning order, and find each prompt's raw source file."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def read_uf(split: str = "uf_binarized") -> pd.DataFrame:
    """Return a UF-binarized split's rows: the prompt, both answers with their lengths in characters, GPT-4's scores."""
    uf = pd.read_parquet(config.INPUTS[split].path)
    chosen = uf.chosen.map(lambda turns: turns[1]["content"])  # turns = [user prompt, assistant answer]
    rejected = uf.rejected.map(lambda turns: turns[1]["content"])
    return pd.DataFrame(
        {
            "uf_row": uf.index,
            "prompt_id": uf.prompt_id,
            "instruction": uf.prompt,
            "chosen_text": chosen,
            "rejected_text": rejected,
            "score_chosen": uf.score_chosen,
            "score_rejected": uf.score_rejected,
            "lc": chosen.str.len(),
            "lr": rejected.str.len(),
        }
    )


def read_selector() -> pd.DataFrame:
    """Return Selective DPO's learning order (Qwen2.5-7B's held-out loss) for each prompt_id, as exact strings."""
    path = config.INPUTS["selector"].path
    selector = pd.read_csv(path, usecols=["prompt_id", "learning_order"], dtype=str, keep_default_na=False)
    if not selector.learning_order.str.fullmatch(r"0\.\d*[1-9]").all():  # rank_pairs sorts them as text
        raise ValueError(f"{path}: a learning_order is not 0.<digits> ending in 1-9, as sorting them as text needs")
    return selector


def rank_pairs(uf: pd.DataFrame, selector: pd.DataFrame) -> pd.DataFrame:
    """Return the pairs with a unique prompt_id that the selector ranks, easiest first, with their rank and slice."""
    unique = uf[~uf.prompt_id.duplicated(keep=False)]
    # Sort the exact strings (0.<digits>, no trailing zero): parsing them as floats could tie or reorder close values.
    pairs = unique.merge(selector, on="prompt_id").sort_values(["learning_order", "prompt_id"]).reset_index(drop=True)
    n = len(pairs)
    pairs["rank"] = np.arange(n)
    pairs["in_h50"] = pairs["rank"] >= n - n // 2  # the half Selective DPO drops
    pairs["slice"] = np.select([pairs["rank"] < n // 5, pairs.in_h50], [config.E20, config.H50], config.MID)
    pairs["tie"] = pairs.score_chosen == pairs.score_rejected
    return pairs


def load_ranked_pairs() -> pd.DataFrame:
    """Return the 60,679 pinned pairs, easiest first; stop if the count is not the pinned one."""
    pairs = rank_pairs(read_uf(), read_selector())
    if len(pairs) != config.N_PAIRS:
        raise ValueError(f"expected {config.N_PAIRS} ranked pairs, got {len(pairs)}")
    return pairs


def raw_paths() -> dict[str, Path]:
    """Return the six raw UltraFeedback files as ``{source: path}``, in name order."""
    names = sorted(name for name in config.INPUTS if name.startswith("uf_raw_"))
    return {name.removeprefix("uf_raw_"): config.INPUTS[name].path for name in names}


def sources(instructions: pd.Series) -> pd.Series:
    """Return the raw UltraFeedback file that holds each exact instruction; the first file in name order wins."""
    source_of: dict[str, str] = {}
    for source, path in raw_paths().items():
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                source_of.setdefault(json.loads(line)["instruction"], source)
    return instructions.map(source_of).rename("source")


def regime(source: pd.Series) -> pd.Series:
    """Return "task" for FLAN and FalseQA (short, objective answers), else "chat"."""
    return pd.Series(np.where(source.isin(["false_qa", "flan"]), "task", "chat"), index=source.index, name="regime")
