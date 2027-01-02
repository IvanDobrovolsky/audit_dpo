"""Shared runtime helpers for the standalone GPU bundle: logging, seeding, tokenizer and artifacts."""

import datetime
import importlib.metadata
import json
import logging
import os
import random
import shutil
import sys
from pathlib import Path

import config
import numpy as np
import pair_metrics
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase, TrainerCallback

logger = logging.getLogger(__name__)


def setup_logging() -> None:
    """Configure timestamped stdout logging for the training scripts and quiet noisy libraries."""
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(module)-14s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout
    )
    for name in (
        "__main__",
        "common",
        "sft",
        "dpo",
        "pair_dpo",
        "two_fold_hardness",
        "generate",
        "smoke_test",
        "run_all",
        "publish_sft",
        "publish_dpo",
        "ref_cache",
        "checkpoint_store",
        "timing",
    ):
        logging.getLogger(name).setLevel(logging.INFO)


def use_bf16() -> bool:
    """Return whether CUDA bf16 is supported on the current host."""
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def set_deterministic(seed: int) -> None:
    """Seed Python, NumPy, PyTorch and enable deterministic GPU algorithms (warn-only for unsupported ops)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_dataset_pointer() -> dict[str, object]:
    """Read dataset.json packed into training_bundle.tar (repo, revision, and each model's method names)."""
    if not config.DATASET_POINTER.exists():
        raise SystemExit(f"common: missing {config.DATASET_POINTER}; build the bundle with make train-bundle")
    return json.loads(config.DATASET_POINTER.read_text(encoding="utf-8"))


def model_methods(pointer: dict[str, object]) -> list[str]:
    """Return the chosen model's DPO methods in dataset.json."""
    return list(pointer["methods"][config.MODEL_SLUG])


def run_dir(method: str, seed: int, out_dir: Path | None = None) -> Path:
    """Return out/<model_slug>/<method>/seed<seed>."""
    base = config.OUT_DIR if out_dir is None else out_dir
    return base / config.MODEL_SLUG / method / f"seed{seed}"


def sft_model_source(seed: int, out_dir: Path | None = None) -> tuple[str, str | None]:
    """Return (model_path_or_repo, revision) for the shared SFT checkpoint, preferring a local finished run."""
    local = run_dir("sft", seed, out_dir)
    if (local / "done.json").exists() and (local / "model").is_dir():
        return str(local / "model"), None
    if (local / "published.json").is_file():  # a new host given the outputs of the host that published it
        record = json.loads((local / "published.json").read_text(encoding="utf-8"))
        return str(record["repo"]), str(record["revision"])
    if config.SFT_MODEL_REPO:
        return config.SFT_MODEL_REPO, config.SFT_MODEL_REVISION or None
    raise SystemExit(
        f"common: SFT checkpoint missing at {local}; run sft.py or set the model's sft_model_repo in config.py"
    )


def is_done(folder: Path) -> bool:
    """Return whether a training run already wrote its completion marker."""
    return (folder / "done.json").exists()


def trained(folder: Path) -> bool:
    """Return whether an SFT or DPO run is finished with its weights here or published, not only marked done."""
    return is_done(folder) and ((folder / "model").is_dir() or (folder / "published.json").is_file())


def check_methods(script: str, named: list[str]) -> None:
    """Stop where uploads could replace published runs: on a new host with the token, only new methods may be named."""
    new_host = bool(config.DPO_MODEL_REVISIONS) and not is_done(run_dir(config.HARDNESS_METHOD, config.SEEDS[0]))
    if not new_host or not Path(config.HF_TOKEN_FILE).is_file():
        return
    if not named:
        raise SystemExit(f"{script}: {config.MODEL_SLUG}'s methods were published from another host; name new ones")
    if published := sorted(set(named) & set(config.DPO_MODEL_REVISIONS)):
        raise SystemExit(f"{script}: {published} are published; this host trains and uploads new methods only")


def whole_checkpoints(tmp_dir: Path) -> list[Path]:
    """Return the HF Trainer checkpoint-* directories under ``tmp_dir`` holding trainer_state.json, which it writes last."""
    return [p for p in tmp_dir.glob("checkpoint-*") if (p / "trainer_state.json").is_file()]


def latest_checkpoint(tmp_dir: Path) -> str | None:
    """Return the newest whole HF Trainer checkpoint-* directory under ``tmp_dir`` for auto-resume, or None."""
    ckpts = whole_checkpoints(tmp_dir)
    if not ckpts:
        return None
    newest = max(ckpts, key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1)
    logger.info("resuming from checkpoint %s", newest)
    return str(newest)


def resume_point(folder: Path) -> str | None:
    """Return a run's newest whole checkpoint to resume from, or None, with its log cut back to the lines before it."""
    checkpoint = latest_checkpoint(folder / "trainer_tmp")
    step = int(Path(checkpoint).name.split("-")[-1]) if checkpoint else -1  # with none, the run begins again
    log = folder / "train_log.jsonl"
    if log.is_file():  # a copy of it from a lost host may hold lines after the checkpoint, or end in part of one
        lines = log.read_text(encoding="utf-8").split("\n")[:-1]
        log.write_text("".join(f"{line}\n" for line in lines if json.loads(line)["step"] <= step), encoding="utf-8")
    return checkpoint


def cleanup_checkpoints(tmp_dir: Path) -> None:
    """Delete rolling optimizer checkpoints after final weights-only model/ is saved to preserve disk space."""
    if tmp_dir.is_dir():
        shutil.rmtree(tmp_dir, ignore_errors=True)


def write_json(path: Path, payload: dict[str, object]) -> None:
    """Write an indented JSON file with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def mark_done(folder: Path, summary: dict[str, object]) -> None:
    """Write done.json so reruns skip this completed stage."""
    payload = {"finished_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), **summary}
    write_json(folder / "done.json", payload)


def runtime_metadata(seed: int, extra: dict[str, object]) -> dict[str, object]:
    """Collect hardware, package versions, and seed info for manifest.json."""
    pkgs = ("torch", "transformers", "trl", "datasets", "accelerate", "pyarrow")
    versions = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "device": gpu,
        "cuda_version": torch.version.cuda,
        "bf16": use_bf16(),
        "deterministic_algorithms": True,
        "tf32": True,  # TF32 matmuls are allowed, so CUDA runs are not bit-exact
        "packages": versions,
        "installed": sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()),
        **extra,
    }


def load_tokenizer(model_name: str, revision: str | None = None) -> PreTrainedTokenizerBase:
    """Load the tokenizer, ensure pad_token is set, and verify ChatML renders without <think> blocks."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    if tokenizer.chat_template:
        probe = [{"role": "user", "content": "Hello"}]
        try:
            rendered = tokenizer.apply_chat_template(
                probe, tokenize=False, add_generation_prompt=True, enable_thinking=config.ENABLE_THINKING
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=True)
        if not config.ENABLE_THINKING and "<think>" in rendered:
            logger.warning("chat template rendered <think> with enable_thinking=False; inspect template")
    return tokenizer


def load_model(model_name: str, revision: str | None = None, *, fp32_weights: bool = False) -> PreTrainedModel:
    """Load a causal LM with SDPA attention: bf16 on CUDA, fp32 on CPU or when fp32_weights is set."""
    # DPO's policy keeps fp32 weights (bf16 autocast still runs the matmuls): in bf16, most updates at the DPO
    # learning rate are below half the rounding step and are lost. Its reference keeps fp32 weights too, so the two
    # compute the same log-probs before the first update.
    dtype = torch.bfloat16 if use_bf16() and not fp32_weights else torch.float32
    kwargs: dict[str, object] = {"torch_dtype": dtype, "attn_implementation": "sdpa"}
    if revision:
        kwargs["revision"] = revision
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.config.use_cache = False
    return model


def stop_token_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """Return the ids a reply may end with: ChatML's <|im_end|>, which SFT trains, then the tokenizer's eos."""
    ids = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id]
    return list(dict.fromkeys(i for i in ids if isinstance(i, int) and i >= 0))


def save_weights_only(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, folder: Path) -> None:
    """Save model weights (safetensors) and tokenizer without optimizer states, stopping at either end token."""
    target = folder / "model"
    target.mkdir(parents=True, exist_ok=True)
    model.generation_config.eos_token_id = stop_token_ids(tokenizer)
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.save_pretrained(target, safe_serialization=True)
    tokenizer.save_pretrained(target)


class JsonlLogCallback(TrainerCallback):
    """Append every Hugging Face Trainer log dict to train_log.jsonl as training runs."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def on_log(
        self, args: object, state: object, control: object, logs: dict[str, object] | None = None, **kw: object
    ) -> None:
        """Write one JSON line with global_step and timestamp."""
        if not logs:
            return
        entry = {"step": getattr(state, "global_step", 0), **logs}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def gpu_memory_metrics() -> dict[str, float]:
    """Return current allocated, reserved, and peak CUDA memory in GiB (empty on CPU)."""
    if not torch.cuda.is_available():
        return {}
    gb = 1024.0**3
    return {
        "sys/gpu_mem_allocated_gb": round(torch.cuda.memory_allocated() / gb, 3),
        "sys/gpu_mem_reserved_gb": round(torch.cuda.memory_reserved() / gb, 3),
        "sys/gpu_mem_peak_gb": round(torch.cuda.max_memory_allocated() / gb, 3),
    }


def health_tracker(*, mode: str, base_lr: float, max_grad_norm: float = 1.0) -> pair_metrics.HealthMetricsTracker:
    """Build a HealthMetricsTracker wired to live CUDA memory counters."""
    return pair_metrics.HealthMetricsTracker(
        mode=mode, base_lr=base_lr, max_grad_norm=max_grad_norm, gpu_mem_fn=gpu_memory_metrics
    )
