"""Time a few SFT steps of each setting in config.SFT_TIMING_SETTINGS on this GPU, trace one step, and save the times."""

import json
import logging
import math
import socket
import subprocess
import sys
import time
from pathlib import Path

import common
import config
import sft
import torch
from transformers import TrainerCallback

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
OUT = config.OUT_DIR / config.MODEL_SLUG / "timing" / socket.gethostname()  # one folder per host: collect sees no clash
# Kernel kinds by name; the rest is "other". SDPA's math fallback runs as matmuls, so it counts as matmul.
KINDS = {
    "attention": ("fmha", "flash", "attention", "attn"),
    "matmul": ("gemm", "cutlass", "nvjet", "xmma", "cublas"),
    "optimizer": ("multi_tensor", "adam", "foreach"),
}
# NVIDIA's dense BF16 peaks, TFLOP/s: its headline figures are sparse, and "Dense is ½ sparse spec shown" (HGX B200).
DENSE_BF16_TFLOPS = {"NVIDIA B200": 2250.0}


class StepTimer(TrainerCallback):
    """Record each optimizer step's end time, token count and loss, and trace the step numbered ``traced``."""

    def __init__(self, traced: int) -> None:
        self.traced, self.ends, self.tokens, self.losses = traced, [], [], []
        self.count_tokens = lambda: 0
        self.profiler: torch.profiler.profile | None = None

    def on_train_begin(self, args: object, state: object, control: object, **kwargs: object) -> None:
        """Start the clock and the peak memory counter."""
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.ends.append(time.perf_counter())
        self.tokens.append(self.count_tokens())

    def on_step_end(self, args: object, state: object, control: object, **kwargs: object) -> None:
        """Stamp the step once the GPU has finished it; start or stop the trace around the traced step."""
        torch.cuda.synchronize()
        self.ends.append(time.perf_counter())
        self.tokens.append(self.count_tokens())
        if state.global_step == self.traced - 1:
            activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            self.profiler = torch.profiler.profile(activities=activities)
            self.profiler.start()
        elif state.global_step == self.traced and self.profiler is not None:
            self.profiler.stop()

    def on_log(
        self, args: object, state: object, control: object, logs: dict[str, float] | None = None, **kwargs: object
    ) -> None:
        """Keep each logged training loss, to compare the settings' losses."""
        if logs and "loss" in logs:
            self.losses.append(float(logs["loss"]))


def kind(kernel: str) -> str:
    """Return a kernel's kind from its name."""
    name = kernel.lower()
    return next((k for k, marks in KINDS.items() if any(m in name for m in marks)), "other")


def busy_seconds(spans: list[tuple[float, float]]) -> float:
    """Return the time, in seconds, that at least one of these (start, end) spans in microseconds covers."""
    total, reach = 0.0, -math.inf
    for start, end in sorted(spans):
        total += max(0.0, end - max(start, reach))
        reach = max(reach, end)
    return total / 1e6


def trace_summary(kernels: list[tuple[str, float, float]], wall: float) -> dict[str, object]:
    """Return the traced step's kernel seconds by kind, its idle seconds and its 15 longest kernels."""
    by_kind: dict[str, float] = dict.fromkeys([*KINDS, "other"], 0.0)
    by_name: dict[str, float] = {}
    for name, start, end in kernels:
        by_kind[kind(name)] += (end - start) / 1e6
        by_name[name] = by_name.get(name, 0.0) + (end - start) / 1e6
    longest = sorted(by_name.items(), key=lambda item: -item[1])[:15]
    return {
        "wall_s": round(wall, 3),
        "kernel_s": {k: round(v, 3) for k, v in by_kind.items()},
        "idle_s": round(wall - busy_seconds([(s, e) for _, s, e in kernels]), 3),
        "longest_kernels_s": {name[:120]: round(seconds, 3) for name, seconds in longest},
    }


def step_summary(ends: list[float], tokens: list[int], timed: int) -> dict[str, float]:
    """Return the mean seconds and tokens of the timed steps: those after the first (warm-up), before the traced one."""
    seconds = [b - a for a, b in zip(ends[1 : timed + 1], ends[2 : timed + 2], strict=True)]
    counts = [b - a for a, b in zip(tokens[1 : timed + 1], tokens[2 : timed + 2], strict=True)]
    return {
        "s_per_step": round(sum(seconds) / timed, 3),
        "step_s": [round(s, 3) for s in seconds],
        "tokens_per_step": round(sum(counts) / timed, 1),
    }


def speed(steps: dict[str, float], matmul_params: int, gpu: str, sft_steps: int) -> dict[str, float | None]:
    """Return the full SFT run's hours at this speed, 6 x matmul params x tokens/s, and its share of the dense peak."""
    tflops = 6 * matmul_params * steps["tokens_per_step"] / steps["s_per_step"] / 1e12
    peak = DENSE_BF16_TFLOPS.get(gpu)
    return {
        "sft_steps": sft_steps,
        "sft_hours": round(steps["s_per_step"] * sft_steps / 3600, 2),
        "tflops": round(tflops, 1),
        "share_of_dense_bf16_peak": round(tflops / peak, 4) if peak else None,
    }


def time_setting(name: str) -> dict[str, object]:
    """Train the real SFT code path for a few steps under one setting and return its times, memory and trace."""
    micro, accum, checkpointing = config.SFT_TIMING_SETTINGS[name]
    seed = config.SEEDS[0]
    common.set_deterministic(seed)
    tokenizer = common.load_tokenizer(config.BASE_MODEL, config.BASE_MODEL_REVISION)
    sft.ensure_assistant_mask_template(tokenizer)
    model = common.load_model(config.BASE_MODEL, config.BASE_MODEL_REVISION)
    matmul_params = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear))
    train_ds, _ = sft.load_sft_splits(seed)
    timer = StepTimer(traced=config.SFT_TIMING_STEPS + 2)
    args = sft.sft_args(
        seed,
        OUT / name,
        batch_size=micro,
        grad_accum=accum,
        eval_steps=0,
        save_steps=0,
        logging_steps=config.SFT_LOGGING_STEPS,
        packing=config.SFT_PACKING,
        max_steps=timer.traced,
        gradient_checkpointing=checkpointing,
    )
    trainer = sft.HealthSFTTrainer(
        model=model, args=args, train_dataset=train_ds, processing_class=tokenizer, callbacks=[timer]
    )
    timer.count_tokens = lambda: trainer._total_train_tokens  # TRL's running count of the tokens trained on
    trainer.train()
    steps = step_summary(timer.ends, timer.tokens, config.SFT_TIMING_STEPS)
    kernels = [
        (e.name, e.time_range.start, e.time_range.end)
        for e in timer.profiler.events()
        if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    gpu = torch.cuda.get_device_name()
    return {
        "setting": name,
        "micro_batch": micro,
        "grad_accum": accum,
        "gradient_checkpointing": checkpointing,
        "gpu": gpu,
        "matmul_params": matmul_params,
        **steps,
        **speed(steps, matmul_params, gpu, math.ceil(len(trainer.train_dataset) / (micro * accum))),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
        "losses": [round(loss, 5) for loss in timer.losses],
        "trace": trace_summary(kernels, timer.ends[-1] - timer.ends[-2]),
    }


def run_each() -> None:
    """Time each setting in its own subprocess, so one out of memory does not stop the rest; log each result."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name in config.SFT_TIMING_SETTINGS:
        path = OUT / f"{name}.json"
        if not path.exists():
            done = subprocess.run([sys.executable, "-u", __file__, config.MODEL_NAME, name], check=False)
            if done.returncode != 0:  # out of memory, most likely: the run log above has its error
                common.write_json(path, {"setting": name, "exit_code": done.returncode})
        result = json.loads(path.read_text(encoding="utf-8"))
        logger.info("timing %s: %s", name, {k: v for k, v in result.items() if k not in ("trace", "step_s", "losses")})


def main() -> None:
    """Time the setting named after the configuration, or, with none named, every setting in turn."""
    named = [arg for arg in sys.argv[1:] if arg in config.SFT_TIMING_SETTINGS]
    if named:
        common.write_json(OUT / f"{named[0]}.json", time_setting(named[0]))
    else:
        run_each()


if __name__ == "__main__":
    common.setup_logging()
    main()
