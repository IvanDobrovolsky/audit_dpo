"""Settings more than one step shares: the seed, the slices, the methods, the folders, the keys and the pinned inputs."""

from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = "dpo-margin-audit|phase0|v1"
E20, MID, H50 = "E20", "MID", "H50"  # the easiest 20%, the middle and the most difficult 50% by learning order
N_PAIRS = 60679  # UF-binarized pairs with a unique prompt_id that Selective DPO ranks

HF_ORG = "auditdpo"  # the team's Hugging Face organization, which holds the published data
HF_TOKEN_FILE = "/etc/secrets/hf"  # a write token for HF_ORG, read only when publishing
# The API keys, each read only from its file, never from an environment variable.
OPENROUTER_KEY_FILE = "/etc/secrets/open-router"  # read by the panel and the benchmark judges on OpenRouter
OPENAI_KEY_FILE = "/etc/secrets/openai"  # read by the benchmark judges on OpenAI's own API

RESULTS = REPO_ROOT / "results"  # every step's small final outputs, named <step>_<what>
RUNS_DIR = REPO_ROOT / "runs"  # the GPU runs' outputs pulled from the hosts, the bundle and the judge logs
# The commits the pipeline pins (audit_dpo/pins.py), never edited by hand: the published eval revision and each model's
# DPO checkpoints, packed with the GPU host's code, which answers with them.
PINS_FILE = REPO_ROOT / "audit_dpo" / "train" / "gpu" / "pins.json"
# The length step's subset column each DPO method keeps; None keeps every pair.
METHODS = {
    "full_dpo": None,
    "selective_dpo": "in_easy50",
    "audit_dpo": None,
    "rand50_dpo": "in_rand50",
    "len50_dpo": "in_len50",
    "easylen50_dpo": "in_easylen50",
}
FLIPPED = "audit_dpo"  # the method that swaps the answers of the pairs the panel flips
# Added after the first results (docs/overview.md, step 6; Qwen3-0.6B in Next steps 2): Selective DPO's easy half with
# the difficult pairs of these panel classes added back, the Reversed ones swapped as in Audit DPO.
ADDED_BACK = {"confirmed_dpo": ("Confirmed",), "confirmedflipped_dpo": ("Confirmed", "Reversed")}
SWAPPING = (FLIPPED, "confirmedflipped_dpo")  # the training sets that swap the answers of the panel's flips
TRAINING_SETS = (*METHODS, *ADDED_BACK)  # every published DPO training set, one per method
ARMS = ("sft", *METHODS)  # the GPU's generate.py answers the benchmarks with the SFT model and every method's
MODEL_ARMS = {  # the arms each model has
    "qwen3-0.6b": (*ARMS, *ADDED_BACK),
    "qwen3-1.7b": (*ARMS, *ADDED_BACK),
    "qwen3-8b": ("sft", "full_dpo", "selective_dpo", "audit_dpo"),  # added 2026-12-31, after the others' results
}
TRAINED_MODELS = tuple(MODEL_ARMS)
SEEDS = (42,)  # as train/gpu/config.py
# Display names, in the order figures and tables list them; the methods in ADDED_BACK are shown marked as post-hoc.
ARM_NAMES = {
    "sft": "SFT",
    "full_dpo": "Full DPO",
    "selective_dpo": "Selective DPO",
    "audit_dpo": "Audit DPO",
    "rand50_dpo": "Rand-50 DPO",
    "len50_dpo": "Len-50 DPO",
    "easylen50_dpo": "Easy-Len-50 DPO",
    "confirmed_dpo": "Confirmed DPO",
    "confirmedflipped_dpo": "Confirmed+Flipped DPO",
}
MODEL_NAMES = {  # name and size
    "qwen3-0.6b": ("Qwen3-0.6B", "0.6B"),
    "qwen3-1.7b": ("Qwen3-1.7B", "1.7B"),
    "qwen3-8b": ("Qwen3-8B", "8B"),
}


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


class Revision(BaseModel):
    """A whole Hugging Face dataset at one commit, for outputs read as a tree of files."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repo: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")

    @property
    def folder(self) -> Path:
        """Return the folder the revision downloads into: data/hf/datasets/<repo>/<revision>."""
        return REPO_ROOT / "data" / "hf" / "datasets" / self.repo / self.revision


Commit = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]


class Pins(BaseModel):
    """The commits in PINS_FILE: the eval revision and, by model and arm, each published checkpoint the pipeline pinned."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    eval: Commit
    checkpoints: dict[str, dict[str, Commit]]


SEGMENT = r"\.?[A-Za-z0-9_-][A-Za-z0-9_.-]*"  # a URL path segment, never "." or "..", which step off the commit


class RawPin(BaseModel):
    """One file of a public GitHub repository or Hugging Face Space, fixed by the commit in its raw URL."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str = Field(
        pattern=rf"^https://(raw\.githubusercontent\.com/{SEGMENT}/{SEGMENT}"
        rf"|huggingface\.co/spaces/{SEGMENT}/{SEGMENT}/resolve)/[0-9a-f]{{40}}(/{SEGMENT})+$"
    )

    @property
    def path(self) -> Path:
        """Return the local copy of the file: data/raw/<host>/<the rest of the URL>."""
        return REPO_ROOT / "data" / "raw" / self.url.removeprefix("https://")


# `make data` downloads every pinned input.
INPUTS: dict[str, Pin] = {
    "uf_binarized": Pin(
        repo="HuggingFaceH4/ultrafeedback_binarized",
        revision="3949bf5f8c17c394422ccfab0c31ea9c20bdeb85",
        file="data/train_prefs-00000-of-00001.parquet",
    ),
    "uf_test": Pin(  # the DPO validation set
        repo="HuggingFaceH4/ultrafeedback_binarized",
        revision="3949bf5f8c17c394422ccfab0c31ea9c20bdeb85",
        file="data/test_prefs-00000-of-00001.parquet",
    ),
    # Selective DPO's learning orders ("selector" is Qwen2.5-7B's): an unmodified copy of github.com/glorgao/
    # SelectiveDPO at commit 52653aa (selective-dpo/curricula/, Apache-2.0), mirrored with the source repo's licence.
    **{
        name: Pin(
            repo="auditdpo/selective-dpo-difficulty-scores",
            revision="3f2c378968cb566c629e265f8cb0422521e38c2a",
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
    # The DPO training sets' manifest (train/publish.py): the rows of each set and the pins they are built from.
    "training_sets": Pin(
        repo="auditdpo/train",
        revision="bc22e074a8bb084f78ab90e1bf8745c876ea10a4",
        file="manifest.json",
    ),
    "length_subsets": Pin(
        repo="auditdpo/length",
        revision="a665c7996e3e5fbd8479b74129662af44a5461e3",
        file="length_subsets.csv",
    ),
    # The judge panel: every answer, the pair table and the audit table, which
    # panel/publish.py publishes together as one revision.
    **{
        name: Pin(repo="auditdpo/panel", revision="f29929fde2984f09cbb88a84027ae6e0f236db48", file=file)
        for name, file in [
            ("panel", "panel.parquet"),
            ("panel_pairs", "pairs.parquet"),
            ("panel_audit", "audit.parquet"),
        ]
    },
    # AlpacaEval 2.0's reference answers (gpt4_1106_preview) and the rows its length-controlled win rate fits with,
    # at the revision the GPU's generate.py reads the 805 instructions from (CC BY-NC 4.0).
    **{
        name: Pin(repo="tatsu-lab/alpaca_eval", revision="2edc6fad8be6b14ea7230aabfd08188da6b8b814", file=file)
        for name, file in [
            ("alpaca_eval_reference", "alpaca_eval_gpt4_baseline.json"),
            ("alpaca_eval_gamed", "df_gamed.csv"),
        ]
    },
    # Arena-Hard-Auto v0.1's 500 questions, at the revision the GPU's generate.py reads them from (Apache-2.0).
    "arena_hard_questions": Pin(
        repo="lmarena-ai/arena-hard-auto-v0.1",
        revision="2a69efe86cff85c593cfd4c2b4491c128e52c6f1",
        file="data/train-00000-of-00001.parquet",
    ),
}

# Files of other projects' repositories, at the commit in each URL: AlpacaEval's, FastChat's and Arena-Hard-Auto's are
# Apache-2.0. Arena-Hard-Auto's is its last commit before the v2.0 rewrite, which still judges v0.1 as its README says.
ALPACA_EVAL_GIT = "https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/cd543a149df89434d8a54582c0151c0b945c3d20"
MT_BENCH_GIT = (
    "https://raw.githubusercontent.com/lm-sys/FastChat/587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/llm_judge/data"
)
ARENA_HARD_GIT = "https://raw.githubusercontent.com/lmarena/arena-hard-auto/3071ef95d913bb5cd632641db336a3b6c7fe4bdd"
RAW_INPUTS: dict[str, RawPin] = {
    # AlpacaEval 2.0's judge prompt (weighted_alpaca_eval_gpt4_turbo's configs.yaml names it).
    "alpaca_eval_prompt": RawPin(
        url=f"{ALPACA_EVAL_GIT}/src/alpaca_eval/evaluators_configs/alpaca_eval_clf_gpt4_turbo/alpaca_eval_clf.txt"
    ),
    # Tests only: AlpacaEval's published judgments of Qwen1.5-1.8B-Chat, to check our scoring reproduces its numbers.
    "alpaca_eval_check": RawPin(
        url=f"{ALPACA_EVAL_GIT}/results/Qwen1.5-1.8B-Chat/weighted_alpaca_eval_gpt4_turbo/annotations.json"
    ),
    # MT-Bench: the judge prompts, GPT-4's reference answers to the math, reasoning and coding questions, and the 80
    # questions, the same file the GPU's generate.py reads.
    "mt_bench_prompts": RawPin(url=f"{MT_BENCH_GIT}/judge_prompts.jsonl"),
    "mt_bench_reference": RawPin(url=f"{MT_BENCH_GIT}/mt_bench/reference_answer/gpt-4.jsonl"),
    "mt_bench_questions": RawPin(url=f"{MT_BENCH_GIT}/mt_bench/question.jsonl"),
    # Tests only: MT-Bench's published GPT-4 judgments (lmsys/mt-bench Space, licence "other"), to check our scoring.
    "mt_bench_check": RawPin(
        url="https://huggingface.co/spaces/lmsys/mt-bench/resolve/a4b674ca573c24143824ac7f60d9173e7081e37d/"
        "data/mt_bench/model_judgment/gpt-4_single.jsonl"
    ),
    # Arena-Hard-Auto v0.1: the judge's prompts and settings, and the baseline's (gpt-4-0314's) answers.
    "arena_hard_judge_config": RawPin(url=f"{ARENA_HARD_GIT}/config/judge_config.yaml"),
    "arena_hard_baseline": RawPin(url=f"{ARENA_HARD_GIT}/data/arena-hard-v0.1/model_answer/gpt-4-0314.jsonl"),
    # Tests only: the questions the official judge fills its prompts with, and two models' answers and their published
    # gpt-4-1106-preview judgments, to check our prompts, verdicts and win rates reproduce the official ones.
    "arena_hard_question_file": RawPin(url=f"{ARENA_HARD_GIT}/data/arena-hard-v0.1/question.jsonl"),
    **{
        f"arena_hard_{kind}_{model}": RawPin(url=f"{ARENA_HARD_GIT}/data/arena-hard-v0.1/{folder}/{model}.jsonl")
        for model in ("gpt-4-0613", "gpt-3.5-turbo-0125")
        for kind, folder in (("answers", "model_answer"), ("check", "model_judgment/gpt-4-1106-preview"))
    },
}

# Whole dataset revisions `make data` downloads: the benchmark replies, judge calls and per-pair losses
# (eval/publish.py, which pins the new one in PINS_FILE), which reproduce reads.
PINS = Pins.model_validate_json(PINS_FILE.read_text(encoding="utf-8"))
REVISIONS: dict[str, Revision] = {"eval": Revision(repo="auditdpo/eval", revision=PINS.eval)}
