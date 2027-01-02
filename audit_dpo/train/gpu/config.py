"""Standalone configuration for SFT and DPO training on the GPU host."""

import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    """The settings that depend on the model and the GPU it trains on."""

    base_model: str
    base_model_revision: str
    slug: str
    stages: tuple[str, ...]  # what run_all.py runs, in order
    sft_batch_size: int
    sft_grad_accum: int
    sft_save_steps: int
    dpo_batch_size: int
    dpo_grad_accum: int
    dpo_save_steps: int
    dpo_precompute_ref_batch_size: int
    dataloader_num_workers: int
    dataset_num_proc: int
    dpo_gpu: str  # the GPU of the published DPO runs (their manifest.json); a method added later trains on it too
    sft_model_repo: str = ""  # the checkpoint publish_sft.py published; used when no local SFT run exists
    sft_model_revision: str = ""  # the commit publish_sft.py logs
    dpo_model_revisions: dict[str, str] = field(default_factory=dict)  # published arm -> commit, for generate.py
    gen_benchmarks: tuple[str, ...] = ("alpaca_eval", "mt_bench")  # what generate.py answers
    # True: each run's published replies (dataset.json's "replies") stay the first lines of its generations.jsonl, and
    # only gen_benchmarks are generated after them.
    extends_published: bool = False
    arm_stages: tuple[str, ...] = ("ref_cache", "dpo", "generate", "publish_dpo")  # what run_all.py runs for named arms
    # Over 0: a checkpoint every this many minutes in place of every save_steps, each copied to <HF_ORG>/<slug>-checkpoints
    # while copy_checkpoints (checkpoint_store.py), and a new host gets the outputs the last one left, so a run a lost
    # spot host stopped goes on.
    save_minutes: int = 0
    copy_checkpoints: bool = True
    sft_gradient_checkpointing: bool = True  # False keeps the activations: faster, more memory


# Each model's published DPO checkpoints, method -> commit: the commit whose weights answered the benchmarks
# (gen_summary.json). The laptop's pipeline pins a new run's in pins.json (audit_dpo/pins.py), packed with this code.
CHECKPOINTS = json.loads(Path(__file__).resolve().with_name("pins.json").read_text(encoding="utf-8"))["checkpoints"]

MODELS = {
    # DPO on one 80 GB A100 or H100 (it peaked at 40.4 GiB allocated, more than a 40 GB A100 holds); SFT ran on one
    # L4. Matches qwen3-1.7b's DPO settings (batch 128).
    "qwen3-0.6b": ModelConfig(
        base_model="Qwen/Qwen3-0.6B-Base",
        base_model_revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        slug="qwen3-0.6b",
        stages=("sft", "dpo", "two_fold_hardness", "generate", "publish_dpo"),
        sft_batch_size=8,
        sft_grad_accum=8,  # effective batch size = 64
        sft_save_steps=250,
        dpo_batch_size=4,
        dpo_grad_accum=32,  # effective batch size = 128, the same as 1.7B
        dpo_save_steps=100,
        dpo_precompute_ref_batch_size=16,
        dataloader_num_workers=8,
        dataset_num_proc=8,
        dpo_gpu="NVIDIA A100-SXM4-80GB",
        sft_model_repo="auditdpo/qwen3-0.6b-sft",
        sft_model_revision="110743850a1f64398f941e530b1511172a367d6d",  # the SFT run, stopping at <|im_end|> too
        dpo_model_revisions=CHECKPOINTS["qwen3-0.6b"],
    ),
    # DPO on one H100 PCIe on Vast.ai, from the published SFT checkpoint pinned below.
    "qwen3-1.7b": ModelConfig(
        base_model="Qwen/Qwen3-1.7B-Base",
        base_model_revision="ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
        slug="qwen3-1.7b",
        stages=("dpo", "two_fold_hardness", "generate"),  # no publish_dpo: the 1.7B runs were uploaded as they finished
        sft_batch_size=8,
        sft_grad_accum=8,  # effective batch size = 64, the same as 0.6B
        sft_save_steps=500,  # a 1.7B checkpoint with optimizer states is ~17-20 GB
        dpo_batch_size=4,
        dpo_grad_accum=32,  # effective batch size = 128, the same as 0.6B
        dpo_save_steps=100,
        dpo_precompute_ref_batch_size=16,
        dataloader_num_workers=8,
        dataset_num_proc=8,
        dpo_gpu="NVIDIA H100 PCIe",
        sft_model_repo="auditdpo/qwen3-1.7b-sft",
        sft_model_revision="416063e281b929eddc7b53f4b3b2fe2b355c4eda",  # the SFT run, stopping at <|im_end|> too
        dpo_model_revisions=CHECKPOINTS["qwen3-1.7b"],
    ),
    # Added 2026-12-31, after the smaller models' results: SFT, then Full, Selective and Audit DPO on one NVIDIA B200
    # (DPO's fp32 weights, gradients and Adam states take about 131 GB); qwen3-8b-replies answers the benchmarks.
    "qwen3-8b": ModelConfig(
        base_model="Qwen/Qwen3-8B-Base",
        base_model_revision="49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
        slug="qwen3-8b",
        stages=("sft", "publish_sft", "ref_cache", "dpo"),
        sft_batch_size=2,
        sft_grad_accum=32,  # effective batch size = 64, the same as 0.6B and 1.7B
        sft_save_steps=0,  # saved every save_minutes instead
        dpo_batch_size=4,
        dpo_grad_accum=32,  # effective batch size = 128, the same as 0.6B and 1.7B
        dpo_save_steps=0,
        dpo_precompute_ref_batch_size=16,
        dataloader_num_workers=8,
        dataset_num_proc=8,
        dpo_gpu="NVIDIA B200",
        # the pipeline pins the SFT checkpoint publish_sft.py publishes as "sft", with the DPO methods
        sft_model_repo="auditdpo/qwen3-8b-sft" if "sft" in CHECKPOINTS.get("qwen3-8b", {}) else "",
        sft_model_revision=CHECKPOINTS.get("qwen3-8b", {}).get("sft", ""),
        dpo_model_revisions={m: c for m, c in CHECKPOINTS.get("qwen3-8b", {}).items() if m != "sft"},
        arm_stages=("ref_cache", "dpo"),
        save_minutes=30,
        copy_checkpoints=False,  # on-demand, so a stop keeps the disk; each DPO copy was about 98 GB of billed upload
        # 2 x 32 without gradient checkpointing: the fastest SFT setting timing.py measured on the B200
        # (docs/overview.md, differences and limits)
        sft_gradient_checkpointing=False,
    ),
}
# Arena-Hard-Auto for the published 0.6B and 1.7B runs (docs/overview.md, Next steps 1 and 2): each size's own model and
# pins, generate only.
MODELS |= {
    f"{name}-arena-hard": replace(
        MODELS[name],
        stages=("generate",),
        arm_stages=("generate",),
        gen_benchmarks=("arena_hard",),
        extends_published=True,
    )
    for name in ("qwen3-0.6b", "qwen3-1.7b")
}
# The 8B benchmark replies, from the checkpoints the qwen3-8b run published, on one GPU of more than 80 GB: the
# longest Arena-Hard-Auto batch took 80,944 MiB (nvidia-smi) on a 96 GB RTX PRO 6000, too close to an 80 GB card's
# 81,920 MiB.
MODELS["qwen3-8b-replies"] = replace(
    MODELS["qwen3-8b"],
    stages=("generate",),
    arm_stages=("generate",),
    gen_benchmarks=("alpaca_eval", "mt_bench", "arena_hard"),
)

# SFT's speed on the 8B host before its long run (timing.py): a few steps of each setting, all with the same data,
# batch 64, lr and loss; its outputs go under out/qwen3-8b/timing/ and it uploads nothing.
MODELS["qwen3-8b-timing"] = replace(MODELS["qwen3-8b"], stages=("timing",), arm_stages=("timing",), save_minutes=0)


def model_from_command_line(argv: list[str]) -> str:
    """Return the configuration named as the argument (run_all.py qwen3-1.7b); stop with the choices otherwise."""
    named = [arg for arg in argv[1:] if arg in MODELS]
    if len(named) != 1:
        sys.exit(f"name one configuration as the argument: {' or '.join(MODELS)}")
    return named[0]


MODEL_NAME = model_from_command_line(sys.argv)  # read on import, so every module and default sees the chosen model
MODEL = MODELS[MODEL_NAME]
BASE_MODEL = MODEL.base_model
BASE_MODEL_REVISION = MODEL.base_model_revision
MODEL_SLUG = MODEL.slug
STAGES = MODEL.stages

SFT_MODEL_REPO = MODEL.sft_model_repo
SFT_MODEL_REVISION = MODEL.sft_model_revision
DPO_MODEL_REVISIONS = MODEL.dpo_model_revisions
DPO_GPU = MODEL.dpo_gpu
HF_ORG = "auditdpo"  # publish_sft.py uploads <HF_ORG>/<slug>-sft, publish_dpo.py <HF_ORG>/<slug>-<MODEL_NAMES[method]>
MODEL_NAMES = {  # each DPO method's model name on Hugging Face; one seed, so no seed in the name
    "full_dpo": "full-dpo",
    "selective_dpo": "selective-dpo",
    "audit_dpo": "audit-dpo",
    "rand50_dpo": "rand-50-dpo",
    "len50_dpo": "len-50-dpo",
    "easylen50_dpo": "easy-len-50-dpo",
    "confirmed_dpo": "confirmed-dpo",  # added after the first results
    "confirmedflipped_dpo": "confirmed-flipped-dpo",  # added after the first results
}
# run_all.py <model> <arm>... runs the model's arm_stages for the named arms only; by default they train from Full
# DPO's published reference log-probs, answer the benchmarks and upload their replies, so the host can stop at the end.
ARM_STAGES = MODEL.arm_stages
HF_TOKEN_FILE = "/etc/secrets/hf"  # Hugging Face token: the publish stages upload with it, generate.py reads it

# Pinned UltraChat-200k SFT dataset (matches Selective DPO's SFT stage; separate from UltraFeedback DPO pairs).
SFT_DATASET = "HuggingFaceH4/ultrachat_200k"
SFT_DATASET_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
SFT_TRAIN_SPLIT = "train_sft"
SFT_EVAL_SPLIT = "test_sft"
SFT_MAX_SAMPLES: int | None = None  # None trains 1 full epoch
SFT_EVAL_MAX_SAMPLES = 2000

# Benchmark prompts for generate.py, pinned: AlpacaEval 2.0, Arena-Hard-Auto v0.1, and MT-Bench from FastChat's own
# question file, whose question_id (81-160) is the key FastChat's judge uses.
ALPACA_EVAL = ("tatsu-lab/alpaca_eval", "2edc6fad8be6b14ea7230aabfd08188da6b8b814")
ARENA_HARD = ("lmarena-ai/arena-hard-auto-v0.1", "2a69efe86cff85c593cfd4c2b4491c128e52c6f1")
MT_BENCH_QUESTIONS = (
    "https://raw.githubusercontent.com/lm-sys/FastChat/587d5cfa1609a43d192cedb8441cac3c17db105d/"
    "fastchat/llm_judge/data/mt_bench/question.jsonl"
)

SEEDS = (42,)

# Benchmark decoding (2026-11-30, before any judging), as Selective DPO follows SimPO: AlpacaEval sampled at
# temperature 0.7 with 2,048 new tokens, Arena-Hard greedy with 4,096, MT-Bench at FastChat's temperature for the
# question's category with 1,024 (fastchat/llm_judge at 587d5cf). Sampling keeps transformers' top-p 1 and top-k 50,
# as FastChat leaves them; SimPO's AlpacaEval configs (SimPO at 1b3e8f3) sample with vLLM and set no top-k, so every
# token stays a candidate there. Below 1e-4 FastChat decodes greedily. Greedy decoding left Qwen3 replies looping to
# the cap (its model card warns of it).
GEN_TEMPERATURE = {"alpaca_eval": 0.7, "arena_hard": 0.0}  # MT-Bench's comes from MT_BENCH_TEMPERATURES
MT_BENCH_TEMPERATURES = {
    "writing": 0.7,
    "roleplay": 0.7,
    "extraction": 0.0,
    "math": 0.0,
    "coding": 0.0,
    "reasoning": 0.0,
    "stem": 0.1,
    "humanities": 0.1,
}
GEN_MAX_NEW_TOKENS = {"alpaca_eval": 2048, "arena_hard": 4096, "mt_bench": 1024}
GEN_TOP_P, GEN_TOP_K = 1.0, 50
GEN_BATCH_SIZE = 16  # one decoding setting per batch; 16 keeps a 4,096-token Arena-Hard batch within one 80 GB GPU
# AlpacaEval and MT-Bench are generated with each run (2026-11-30). Arena-Hard-Auto's batches keep their numbers and
# seeds, so a configuration that extends the published runs generates only its batches.
GEN_BENCHMARKS = MODEL.gen_benchmarks
EXTENDS_PUBLISHED = MODEL.extends_published
DATASET_POINTER = Path(__file__).resolve().with_name("dataset.json")
OUT_DIR = Path(__file__).resolve().with_name("out")

# Selective DPO's limits, run under TRL 0.24's keep_end: every prompt keeps its last 512 tokens, then the chosen and
# the rejected sequence each keep their last 1,024. Selective DPO's TRL 0.11.4 cuts the prompt only when prompt and
# longer answer pass 1,024, then, if still too long, both answers to their first 512 (docs/overview.md, differences
# and limits).
MAX_LENGTH = 1024
MAX_PROMPT_LENGTH = 512
TRUNCATION_MODE = "keep_end"
ENABLE_THINKING = False

SFT_EPOCHS = 1
SFT_LR = 2e-5
SFT_BATCH_SIZE = MODEL.sft_batch_size
SFT_GRAD_ACCUM = MODEL.sft_grad_accum
SFT_GRADIENT_CHECKPOINTING = MODEL.sft_gradient_checkpointing
SFT_WARMUP_RATIO = 0.05
SFT_EVAL_STEPS = 250
SFT_SAVE_STEPS = MODEL.sft_save_steps
SFT_LOGGING_STEPS = 5
SFT_PACKING = True
# timing.py's settings: name -> (micro-batch, accumulation steps, gradient checkpointing). Padding-free packing joins
# a micro-batch's packs into one row, so a smaller micro-batch makes shorter rows.
SFT_TIMING_SETTINGS = {
    "8x8-checkpointing": (8, 8, True),
    "8x8": (8, 8, False),
    "1x64": (1, 64, False),
    "2x32": (2, 32, False),
}
SFT_TIMING_STEPS = 10  # timed steps, after one warm-up step and before one traced step

DPO_EPOCHS = 1
# Selective DPO's recipe for Qwen2.5-7B (selective-dpo/recipes/qwen-2.5-7b-uf-ob1.0-seed42.yaml @52653aa): beta 0.01,
# lr 8e-7, batch 128 (4 x 4 x 8 GPUs), cosine, warmup 0.1, 1 epoch, max length 1024 / prompt 512 under TRL 0.11.4
# (see MAX_LENGTH for how TRL 0.24 truncates them here).
DPO_BETA = 0.01
DPO_LR = 8e-7
DPO_BATCH_SIZE = MODEL.dpo_batch_size
DPO_GRAD_ACCUM = MODEL.dpo_grad_accum
DPO_WARMUP_RATIO = 0.1
DPO_EVAL_STEPS = 100
DPO_SAVE_STEPS = MODEL.dpo_save_steps
DPO_LOGGING_STEPS = 5
SAVE_TOTAL_LIMIT = 2  # keep at most 2 rolling checkpoints and delete trainer_tmp on completion
SAVE_MINUTES = MODEL.save_minutes
COPY_CHECKPOINTS = MODEL.copy_checkpoints
DPO_PRECOMPUTE_REF_BATCH_SIZE = MODEL.dpo_precompute_ref_batch_size

DATALOADER_NUM_WORKERS = MODEL.dataloader_num_workers
DATASET_NUM_PROC = MODEL.dataset_num_proc
HARDNESS_METHOD = "full_dpo"
