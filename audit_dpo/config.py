"""Settings every experiment shares: the seed, the slice names, the pair count, the token path and the pinned inputs."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = "dpo-margin-audit|phase0|v1"
E20, MID, H50 = "E20", "MID", "H50"  # the easiest 20%, the middle and the hardest 50% by learning order
N_PAIRS = 60679  # UF-binarized pairs with a unique prompt_id that Selective DPO ranks

HF_ORG = "auditdpo"  # the team's Hugging Face organization, which holds the published data
HF_TOKEN_FILE = "/etc/secrets/hf"  # a write token for HF_ORG, read only when publishing


class Pin(BaseModel):
    """One file of a Hugging Face dataset, fixed by the commit it is read at."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repo: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")  # a commit id, never a branch or tag
    file: str

    @property
    def folder(self) -> Path:
        """Return the folder the file downloads into: data/hf/datasets/<repo>/<revision>."""
        return REPO_ROOT / "data" / "hf" / "datasets" / self.repo / self.revision

    @property
    def path(self) -> Path:
        """Return the local copy of the file."""
        return self.folder / self.file


# `make data` downloads every pinned input.
INPUTS: dict[str, Pin] = {
    "uf_binarized": Pin(
        repo="HuggingFaceH4/ultrafeedback_binarized",
        revision="3949bf5f8c17c394422ccfab0c31ea9c20bdeb85",
        file="data/train_prefs-00000-of-00001.parquet",
    ),
    "uf_test": Pin(  # Experiment 2's validation set
        repo="HuggingFaceH4/ultrafeedback_binarized",
        revision="3949bf5f8c17c394422ccfab0c31ea9c20bdeb85",
        file="data/test_prefs-00000-of-00001.parquet",
    ),
    # Selective DPO's learning orders ("selector" is Qwen2.5-7B's): an unmodified copy of github.com/glorgao/
    # SelectiveDPO at commit 52653aa (selective-dpo/curricula/, Apache-2.0), mirrored with the source repo's licence.
    **{
        name: Pin(
            repo="auditdpo/selective-dpo-difficulty-scores",
            revision="7a1fa93b074d5cd0ae6680ac0b34579c76e7c295",
            file=f"selective-dpo/curricula/{model}_ultrafeedback_binarized_learning_order.csv",
        )
        for name, model in [
            ("selector", "qwen-2.5-7b"),
            ("selector_gemma", "gemma"),
            ("selector_llama", "llama"),
            ("selector_mistral", "mistral"),
        ]
    },
    "hs3_train": Pin(
        repo="nvidia/HelpSteer3",
        revision="f6d145777bcbde96137596340fab89793acd1031",
        file="preference/train.jsonl.gz",
    ),
    # Raw UltraFeedback, one file per prompt source, which splits the prompts into task and chat.
    **{
        f"uf_raw_{source}": Pin(
            repo="openbmb/UltraFeedback",
            revision="40b436560ca83a8dba36114c22ab3c66e43f6d5e",
            file=f"{source}.jsonl",
        )
        for source in ["evol_instruct", "false_qa", "flan", "sharegpt", "truthful_qa", "ultrachat"]
    },
    "length_subsets": Pin(
        repo="auditdpo/length-subsets",
        revision="552b529b59fc72c6bae9fc668c860fc1fe0ef713",
        file="length_subsets.csv",
    ),
    # Experiment 1's judge panel: every answer, the pair table and the audit table, which
    # experiment_01_judge_panel/publish.py publishes together as one revision.
    **{
        name: Pin(repo="auditdpo/panel", revision="48c8ae4c9f23ff1331289541922fd9d4a9f2cb61", file=file)
        for name, file in [
            ("panel", "panel.parquet"),
            ("panel_pairs", "pairs.parquet"),
            ("panel_audit", "audit.parquet"),
        ]
    },
}
