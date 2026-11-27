"""Build Experiment 2's training files, one per method, and the validation file, from the pinned inputs."""

import json
import logging
import sys

import pandas as pd

import audit_dpo.config
import audit_dpo.log
from audit_dpo import huggingface, ultrafeedback
from experiment_02_label_swap import config

logger = logging.getLogger(__name__)

SUBSET_COLUMNS = [c for c in config.METHODS.values() if c]
INPUTS = ["uf_binarized", "uf_test", "selector", "length_subsets", "panel_pairs"]


def ranked_pairs() -> pd.DataFrame:
    """Return the 60,679 ranked pairs with the length-subsets columns and the panel's flip (0 outside H50 and E20)."""
    pairs = ultrafeedback.load_ranked_pairs()[["prompt_id", "instruction", "chosen_text", "rejected_text"]]
    path = audit_dpo.config.INPUTS["length_subsets"].path
    subsets = pd.read_csv(path, usecols=["prompt_id", *SUBSET_COLUMNS], dtype={"prompt_id": str})
    flips = pd.read_parquet(audit_dpo.config.INPUTS["panel_pairs"].path, columns=["prompt_id", "flip"])
    table = pairs.merge(subsets, on="prompt_id", how="left", validate="1:1")
    table = table.merge(flips, on="prompt_id", how="left", validate="1:1")
    return table.assign(flip=table.flip.fillna(0).astype(int))


def training_set(pairs: pd.DataFrame, method: str) -> pd.DataFrame:
    """Return a method's pairs as prompt_id, prompt, chosen and rejected, sorted by prompt_id."""
    column = config.METHODS[method]
    rows = pairs if column is None else pairs[pairs[column] == 1]
    swap = (rows.flip == 1) & (method == config.FLIPPED)
    out = pd.DataFrame(
        {
            "prompt_id": rows.prompt_id,
            "prompt": rows.instruction,
            "chosen": rows.rejected_text.where(swap, rows.chosen_text),
            "rejected": rows.chosen_text.where(swap, rows.rejected_text),
        }
    )
    return out.sort_values("prompt_id", ignore_index=True)


def validation_set() -> pd.DataFrame:
    """Return UF-binarized's test_prefs as prompt_id, prompt, chosen and rejected, in its own order."""
    uf = ultrafeedback.read_uf("uf_test")
    return pd.DataFrame(
        {"prompt_id": uf.prompt_id, "prompt": uf.instruction, "chosen": uf.chosen_text, "rejected": uf.rejected_text}
    )


def check(pairs: pd.DataFrame, sets: dict[str, pd.DataFrame]) -> None:
    """Stop with one line unless every subset column is filled, the full sets have every pair and each half 30,340."""
    if pairs[SUBSET_COLUMNS].isna().any(axis=None):
        sys.exit("bundle: a ranked pair has no length-subsets row; are the pins from the same pairs?")
    n = audit_dpo.config.N_PAIRS
    sizes = {m: len(s) for m, s in sets.items() if m in config.METHODS}
    expected = {m: n if c is None else n - n // 2 for m, c in config.METHODS.items()}  # Easy-50 keeps the easier half
    if sizes != expected:
        sys.exit(f"bundle: training set sizes {sizes} are not {expected}")


def manifest(pairs: pd.DataFrame, sets: dict[str, pd.DataFrame]) -> str:
    """Return manifest.json: the rows of each file, the flips Audit DPO swaps, and the pinned inputs."""
    pins = {
        name: f"{pin.repo}@{pin.revision}/{pin.file}" for name, pin in audit_dpo.config.INPUTS.items() if name in INPUTS
    }
    summary = {"rows": {name: len(s) for name, s in sets.items()}, "audit_dpo_swapped": int(pairs.flip.sum())}
    return json.dumps(summary | {"inputs": pins}, indent=1, ensure_ascii=False) + "\n"


def main() -> None:
    """Write every method's training file, the validation file and the manifest to runs/exp2/data/."""
    pairs = ranked_pairs()
    sets = {method: training_set(pairs, method) for method in config.METHODS} | {"validation": validation_set()}
    check(pairs, sets)
    config.DATA.mkdir(parents=True, exist_ok=True)
    for name, data in sets.items():
        (config.DATA / f"{name}.parquet").write_bytes(huggingface.parquet(data))
    (config.DATA / "manifest.json").write_text(manifest(pairs, sets), encoding="utf-8")
    logger.info("%s in %s", ", ".join(f"{n} {len(s):,}" for n, s in sets.items()), config.DATA)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
