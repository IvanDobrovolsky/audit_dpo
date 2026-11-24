"""Settings shared by the experiments: the seed, the slice names, the pinned inputs and the expected pair counts."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

type JSON = dict[str, JSON] | list[JSON] | str | int | float | bool | None

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = "dpo-margin-audit|phase0|v1"
E20, MID, H50 = "E20", "MID", "H50"  # the easiest 20%, the middle and the hardest 50% by learning order

HF_ORG = "auditdpo"  # the team's Hugging Face organization, which holds the published data
HF_TOKEN_FILE = "/etc/secrets/hf"

# Paths are relative to the repo root. A pinned revision or commit fixes each file's contents.
INPUTS: dict[str, dict[str, str]] = {
    "uf_binarized": {
        "repo": "HuggingFaceH4/ultrafeedback_binarized",
        "revision": "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85",
        "file": "data/train_prefs-00000-of-00001.parquet",
        "local": "data/hf/datasets/HuggingFaceH4/ultrafeedback_binarized/3949bf5f8c17c394422ccfab0c31ea9c20bdeb85/data/train_prefs-00000-of-00001.parquet",
    },
    # Selective DPO's learning orders: an unmodified copy of github.com/glorgao/SelectiveDPO at commit 52653aa
    # (selective-dpo/curricula/, Apache-2.0), mirrored on Hugging Face with the source repo's licence.
    "selector": {
        "repo": "auditdpo/selective-dpo-orderings",
        "revision": "7a1fa93b074d5cd0ae6680ac0b34579c76e7c295",
        "file": "selective-dpo/curricula/qwen-2.5-7b_ultrafeedback_binarized_learning_order.csv",
        "local": "data/hf/datasets/auditdpo/selective-dpo-orderings/7a1fa93b074d5cd0ae6680ac0b34579c76e7c295/selective-dpo/curricula/qwen-2.5-7b_ultrafeedback_binarized_learning_order.csv",
    },
    "selector_gemma": {
        "repo": "auditdpo/selective-dpo-orderings",
        "revision": "7a1fa93b074d5cd0ae6680ac0b34579c76e7c295",
        "file": "selective-dpo/curricula/gemma_ultrafeedback_binarized_learning_order.csv",
        "local": "data/hf/datasets/auditdpo/selective-dpo-orderings/7a1fa93b074d5cd0ae6680ac0b34579c76e7c295/selective-dpo/curricula/gemma_ultrafeedback_binarized_learning_order.csv",
    },
    "selector_llama": {
        "repo": "auditdpo/selective-dpo-orderings",
        "revision": "7a1fa93b074d5cd0ae6680ac0b34579c76e7c295",
        "file": "selective-dpo/curricula/llama_ultrafeedback_binarized_learning_order.csv",
        "local": "data/hf/datasets/auditdpo/selective-dpo-orderings/7a1fa93b074d5cd0ae6680ac0b34579c76e7c295/selective-dpo/curricula/llama_ultrafeedback_binarized_learning_order.csv",
    },
    "selector_mistral": {
        "repo": "auditdpo/selective-dpo-orderings",
        "revision": "7a1fa93b074d5cd0ae6680ac0b34579c76e7c295",
        "file": "selective-dpo/curricula/mistral_ultrafeedback_binarized_learning_order.csv",
        "local": "data/hf/datasets/auditdpo/selective-dpo-orderings/7a1fa93b074d5cd0ae6680ac0b34579c76e7c295/selective-dpo/curricula/mistral_ultrafeedback_binarized_learning_order.csv",
    },
    "hs3_train": {
        "repo": "nvidia/HelpSteer3",
        "revision": "f6d145777bcbde96137596340fab89793acd1031",
        "file": "preference/train.jsonl.gz",
        "local": "data/hf/datasets/nvidia/HelpSteer3/f6d145777bcbde96137596340fab89793acd1031/preference/train.jsonl.gz",
    },
    # Raw UltraFeedback files, pinned for each prompt's source: task (flan, false_qa) or chat (the rest).
    "uf_raw_evol_instruct": {
        "repo": "openbmb/UltraFeedback",
        "revision": "40b436560ca83a8dba36114c22ab3c66e43f6d5e",
        "file": "evol_instruct.jsonl",
        "local": "data/hf/datasets/openbmb/UltraFeedback/40b436560ca83a8dba36114c22ab3c66e43f6d5e/evol_instruct.jsonl",
    },
    "uf_raw_false_qa": {
        "repo": "openbmb/UltraFeedback",
        "revision": "40b436560ca83a8dba36114c22ab3c66e43f6d5e",
        "file": "false_qa.jsonl",
        "local": "data/hf/datasets/openbmb/UltraFeedback/40b436560ca83a8dba36114c22ab3c66e43f6d5e/false_qa.jsonl",
    },
    "uf_raw_flan": {
        "repo": "openbmb/UltraFeedback",
        "revision": "40b436560ca83a8dba36114c22ab3c66e43f6d5e",
        "file": "flan.jsonl",
        "local": "data/hf/datasets/openbmb/UltraFeedback/40b436560ca83a8dba36114c22ab3c66e43f6d5e/flan.jsonl",
    },
    "uf_raw_sharegpt": {
        "repo": "openbmb/UltraFeedback",
        "revision": "40b436560ca83a8dba36114c22ab3c66e43f6d5e",
        "file": "sharegpt.jsonl",
        "local": "data/hf/datasets/openbmb/UltraFeedback/40b436560ca83a8dba36114c22ab3c66e43f6d5e/sharegpt.jsonl",
    },
    "uf_raw_truthful_qa": {
        "repo": "openbmb/UltraFeedback",
        "revision": "40b436560ca83a8dba36114c22ab3c66e43f6d5e",
        "file": "truthful_qa.jsonl",
        "local": "data/hf/datasets/openbmb/UltraFeedback/40b436560ca83a8dba36114c22ab3c66e43f6d5e/truthful_qa.jsonl",
    },
    "uf_raw_ultrachat": {
        "repo": "openbmb/UltraFeedback",
        "revision": "40b436560ca83a8dba36114c22ab3c66e43f6d5e",
        "file": "ultrachat.jsonl",
        "local": "data/hf/datasets/openbmb/UltraFeedback/40b436560ca83a8dba36114c22ab3c66e43f6d5e/ultrachat.jsonl",
    },
    "length_subsets": {
        "repo": "auditdpo/length-subsets",
        "revision": "552b529b59fc72c6bae9fc668c860fc1fe0ef713",
        "file": "length_subsets.csv",
        "local": "data/hf/datasets/auditdpo/length-subsets/552b529b59fc72c6bae9fc668c860fc1fe0ef713/length_subsets.csv",
    },
}


class PairCounts(TypedDict):
    """Expected counts of UF-binarized rows, of the ranked pairs and of their slices."""

    n_rows_raw: int
    n_duplicated_ids: int
    n_duplicated_rows: int
    n_pairs: int
    n_missing_from_selector: int
    e20: int
    h50: int
    strata_expected: dict[str, int]


PAIR_COUNTS: PairCounts = {
    "n_rows_raw": 61135,
    "n_duplicated_ids": 11,
    "n_duplicated_rows": 22,
    "n_pairs": 60679,
    "n_missing_from_selector": 434,
    "e20": 12135,
    "h50": 30339,
    "strata_expected": {"H50_nontie": 25288, "H50_tie": 5051, "E20_nontie": 11364, "E20_tie": 771},
}


def repo_path(rel: str | Path) -> Path:
    """Return the absolute path of a repository-relative path."""
    return REPO_ROOT / rel


def input_path(name: str) -> Path:
    """Return the absolute path of a pinned input's local copy."""
    return repo_path(INPUTS[name]["local"])
