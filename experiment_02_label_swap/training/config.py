"""Standalone configuration for Experiment 2 SFT and DPO training on the GPU host."""

from pathlib import Path

BASE_MODEL = "Qwen/Qwen3-0.6B-Base"
BASE_MODEL_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
MODEL_SLUG = "qwen3-0.6b"

# Optional published SFT checkpoint on Hugging Face (e.g., "auditdpo/qwen3-0.6b-sft" + 40-char commit SHA).
# When set and no local SFT checkpoint exists, dpo.py and two_fold_hardness.py load from this pinned repo directly.
SFT_MODEL_REPO = ""
SFT_MODEL_REVISION = ""

# Pinned UltraChat-200k SFT dataset (matches Selective DPO's SFT stage; separate from UltraFeedback DPO pairs).
SFT_DATASET = "HuggingFaceH4/ultrachat_200k"
SFT_DATASET_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
SFT_TRAIN_SPLIT = "train_sft"
SFT_EVAL_SPLIT = "test_sft"
SFT_MAX_SAMPLES: int | None = None  # set e.g. 50000 for a faster ~15 min SFT run; None trains 1 full epoch (~50 min)
SFT_EVAL_MAX_SAMPLES = 2000

SEEDS = (42,)
DATASET_POINTER = Path(__file__).resolve().with_name("dataset.json")
OUT_DIR = Path(__file__).resolve().with_name("out")

MAX_LENGTH = 1024
MAX_PROMPT_LENGTH = 512
TRUNCATION_MODE = "keep_end"
ENABLE_THINKING = False

SFT_EPOCHS = 1
SFT_LR = 2e-5
SFT_BATCH_SIZE = 4
SFT_GRAD_ACCUM = 16  # effective batch size = 64
SFT_WARMUP_RATIO = 0.05
SFT_EVAL_STEPS = 250
SFT_SAVE_STEPS = 125  # ~1 hour on L4 (28.5 s/step)
SFT_LOGGING_STEPS = 5
SFT_PACKING = True

DPO_EPOCHS = 1
DPO_BETA = 0.1
DPO_LR = 5e-6
DPO_BATCH_SIZE = 2
DPO_GRAD_ACCUM = 32  # effective batch size = 64 (small micro-batch for Qwen3's 152k-vocab logits in 24 GB VRAM)
DPO_WARMUP_RATIO = 0.1
DPO_EVAL_STEPS = 200
DPO_SAVE_STEPS = 150  # ~1 hour on L4 (~23 s/step)
DPO_LOGGING_STEPS = 5
SAVE_TOTAL_LIMIT = 2  # keep at most 2 rolling checkpoints (~9.6 GB) and delete trainer_tmp on completion
DPO_PRECOMPUTE_REF_BATCH_SIZE = 4

DATALOADER_NUM_WORKERS = 4
DATASET_NUM_PROC = 4  # parallel CPU workers for TRL dataset tokenization/packing (matches 4-vCPU VM)
RUN_TWO_FOLD_HARDNESS = True
HARDNESS_METHOD = "full_dpo"

WANDB_ENTITY = ""  # leave empty for default entity, or set to a new W&B team name (e.g. "audit-dpo-team")
WANDB_PROJECT = "audit-dpo"
WANDB_ENABLED = True
