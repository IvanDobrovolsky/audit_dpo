"""Constants shared by the experiments: the seed, the pinned inputs and the expected pair counts."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = "dpo-margin-audit|phase0|v1"

# Paths are relative to the repo root.
INPUTS: dict[str, dict[str, str]] = {
    "uf_binarized": {
        "repo": "HuggingFaceH4/ultrafeedback_binarized",
        "revision": "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85",
        "file": "data/train_prefs-00000-of-00001.parquet",
        "sha256": "0f951ca4502001d31f3e4c70716ae51d20e4ce4f847d12b6a6695a40d4d353a8",
        "local": "data/hf/datasets/HuggingFaceH4/ultrafeedback_binarized/3949bf5f8c17c394422ccfab0c31ea9c20bdeb85/data/train_prefs-00000-of-00001.parquet",
    },
    "selector": {
        "repo": "glorgao/SelectiveDPO",
        "commit": "52653aa7528cd04c9a5e1fa5fc06c5077c230a3f",
        "file": "selective-dpo/curricula/qwen-2.5-7b_ultrafeedback_binarized_learning_order.csv",
        "sha256": "dff256d2eeffb75dffb6ed99e6a66face32fdad4a9a2cd7cd05b7acdafe5ea13",
        "git_blob_sha1": "5a705a176e744e615065c7d22e2b2666bf56eb3f",
        "local": "data/github/glorgao/SelectiveDPO/52653aa7528cd04c9a5e1fa5fc06c5077c230a3f/selective-dpo/curricula/qwen-2.5-7b_ultrafeedback_binarized_learning_order.csv",
        "local_fallback": "data/gao_qwen-2.5-7b.csv",
    },
    "selector_gemma": {
        "repo": "glorgao/SelectiveDPO",
        "commit": "52653aa7528cd04c9a5e1fa5fc06c5077c230a3f",
        "file": "selective-dpo/curricula/gemma_ultrafeedback_binarized_learning_order.csv",
        "sha256": "ed0f66febe1c796a4c8ebca78d9a35e0d20d2dca31fad6335eb0faa227e81b7e",
        "git_blob_sha1": "f05c2eee68d0089aa9a430c9b52a8d993fd9d4f2",
        "local": "data/gao_gemma.csv",
    },
    "selector_llama": {
        "repo": "glorgao/SelectiveDPO",
        "commit": "52653aa7528cd04c9a5e1fa5fc06c5077c230a3f",
        "file": "selective-dpo/curricula/llama_ultrafeedback_binarized_learning_order.csv",
        "sha256": "ac051ddbf7ded4a2a84f62e881cab3421146347fc530848946e8829c049128ec",
        "git_blob_sha1": "29afa70252b10db95360db491f04a48ad3e4f3ca",
        "local": "data/gao_llama.csv",
    },
    "selector_mistral": {
        "repo": "glorgao/SelectiveDPO",
        "commit": "52653aa7528cd04c9a5e1fa5fc06c5077c230a3f",
        "file": "selective-dpo/curricula/mistral_ultrafeedback_binarized_learning_order.csv",
        "sha256": "256d03ce45617b9a806a6cc2fbcbcd1cf85c7108cee4dee3bbbb79accbd5cd18",
        "git_blob_sha1": "6e72e5b07fceddbfb735785528e6af9d7dd66251",
        "local": "data/gao_mistral.csv",
    },
    "hs3_train": {
        "repo": "nvidia/HelpSteer3",
        "revision": "f6d145777bcbde96137596340fab89793acd1031",
        "file": "preference/train.jsonl.gz",
        "sha256": "32b52e1d378f8dab1e4c9ae549da49a5d6fc0875aeafe3f9139e6053beb906bb",
        "local": "data/hf/datasets/nvidia/HelpSteer3/f6d145777bcbde96137596340fab89793acd1031/preference/train.jsonl.gz",
    },
    # Raw UltraFeedback files, pinned for each prompt's source: task (flan, false_qa) or chat (the rest).
    "uf_raw_evol_instruct": {
        "repo": "openbmb/UltraFeedback",
        "revision": "40b436560ca83a8dba36114c22ab3c66e43f6d5e",
        "file": "evol_instruct.jsonl",
        "sha256": "1845a636816a6e713ca8f508372d4386cb82c8864b047da89c57ed9d1e3fa76a",
        "local": "data/hf/datasets/openbmb/UltraFeedback/40b436560ca83a8dba36114c22ab3c66e43f6d5e/evol_instruct.jsonl",
    },
    "uf_raw_false_qa": {
        "repo": "openbmb/UltraFeedback",
        "revision": "40b436560ca83a8dba36114c22ab3c66e43f6d5e",
        "file": "false_qa.jsonl",
        "sha256": "b6ad211ac4ddef226de715d5e5a7fa4f518dc6498acca75ab810cf9565180901",
        "local": "data/hf/datasets/openbmb/UltraFeedback/40b436560ca83a8dba36114c22ab3c66e43f6d5e/false_qa.jsonl",
    },
    "uf_raw_flan": {
        "repo": "openbmb/UltraFeedback",
        "revision": "40b436560ca83a8dba36114c22ab3c66e43f6d5e",
        "file": "flan.jsonl",
        "sha256": "6b9208c7f7af7270046814c7a91a65e5bd9eb6b085096712d4d6a0ee8255e490",
        "local": "data/hf/datasets/openbmb/UltraFeedback/40b436560ca83a8dba36114c22ab3c66e43f6d5e/flan.jsonl",
    },
    "uf_raw_sharegpt": {
        "repo": "openbmb/UltraFeedback",
        "revision": "40b436560ca83a8dba36114c22ab3c66e43f6d5e",
        "file": "sharegpt.jsonl",
        "sha256": "f0b7ef2bf54d100acb056646c2993c5f66429ee6d621e2e19105041aa271ef4c",
        "local": "data/hf/datasets/openbmb/UltraFeedback/40b436560ca83a8dba36114c22ab3c66e43f6d5e/sharegpt.jsonl",
    },
    "uf_raw_truthful_qa": {
        "repo": "openbmb/UltraFeedback",
        "revision": "40b436560ca83a8dba36114c22ab3c66e43f6d5e",
        "file": "truthful_qa.jsonl",
        "sha256": "e3f3281de0cfe9061d178819ffc4d4cbd0104fcf817d73b6ee7331fd56fff3de",
        "local": "data/hf/datasets/openbmb/UltraFeedback/40b436560ca83a8dba36114c22ab3c66e43f6d5e/truthful_qa.jsonl",
    },
    "uf_raw_ultrachat": {
        "repo": "openbmb/UltraFeedback",
        "revision": "40b436560ca83a8dba36114c22ab3c66e43f6d5e",
        "file": "ultrachat.jsonl",
        "sha256": "1955e9268ae30eeb414068c2fe482def21a76cbfa6b0a63f4319a8ab19f900ff",
        "local": "data/hf/datasets/openbmb/UltraFeedback/40b436560ca83a8dba36114c22ab3c66e43f6d5e/ultrachat.jsonl",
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
