"""Tests of timing.py's arithmetic, the 8B SFT speed test, without torch or a GPU."""

import sys
import types

import pytest
from training_loader import load_training_module


@pytest.fixture
def timing(monkeypatch, tmp_path):
    """Load timing.py for qwen3-8b-timing with stand-ins for torch, transformers and the other host modules."""
    monkeypatch.setattr(sys, "argv", ["timing.py", "qwen3-8b-timing"])
    tcfg = load_training_module("config")
    monkeypatch.setattr(tcfg, "OUT_DIR", tmp_path)
    monkeypatch.setitem(sys.modules, "config", tcfg)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(TrainerCallback=object))
    for name in ("common", "sft"):
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace())
    return load_training_module("timing")


def test_the_timing_configuration_runs_only_timing_and_saves_nothing(timing):
    settings = sys.modules["config"]
    assert settings.STAGES == ("timing",) and settings.SAVE_MINUTES == 0 and settings.MODEL_SLUG == "qwen3-8b"
    assert {micro * accum for micro, accum, _ in settings.SFT_TIMING_SETTINGS.values()} == {64}


def test_kernels_are_sorted_by_name(timing):
    assert timing.kind("nvjet_tst_128x256_64x4_2x1_v_bz_TNT") == "matmul"
    assert timing.kind("fmha_cutlassB_bf16_aligned_64x64_k128_sm80") == "attention"
    assert timing.kind("void at::native::multi_tensor_apply_kernel<...>") == "optimizer"
    assert timing.kind("void at::native::elementwise_kernel<...>") == "other"


def test_busy_time_counts_overlapping_spans_once(timing):
    assert timing.busy_seconds([(0, 2e6), (1e6, 3e6), (5e6, 6e6), (5.5e6, 5.6e6)]) == pytest.approx(4.0)
    assert timing.busy_seconds([]) == 0.0


def test_the_trace_splits_kernel_time_by_kind_and_idle_time(timing):
    kernels = [("gemm_a", 0, 1e6), ("gemm_a", 1e6, 2e6), ("fmha_b", 2e6, 2.5e6), ("copy", 2.5e6, 2.6e6)]
    summary = timing.trace_summary(kernels, wall=4.0)
    assert summary["kernel_s"] == {"attention": 0.5, "matmul": 2.0, "optimizer": 0.0, "other": 0.1}
    assert summary["idle_s"] == pytest.approx(1.4)
    assert list(summary["longest_kernels_s"]) == ["gemm_a", "fmha_b", "copy"]


def test_timed_steps_leave_out_the_warm_up_and_the_traced_step(timing):
    ends = [0.0, 100.0, 102.0, 105.0, 200.0]  # train begin, warm-up, two timed steps, traced
    tokens = [0, 10, 30, 60, 100]
    steps = timing.step_summary(ends, tokens, timed=2)
    assert steps == {"s_per_step": 2.5, "step_s": [2.0, 3.0], "tokens_per_step": 25.0}


def test_speed_gives_hours_and_the_share_of_the_dense_peak(timing):
    steps = {"s_per_step": 15.59, "tokens_per_step": 61874.0}
    fast = timing.speed(steps, matmul_params=7_568_000_000, gpu="NVIDIA B200", sft_steps=2972)
    assert fast["sft_hours"] == pytest.approx(12.87, abs=0.01)
    assert fast["share_of_dense_bf16_peak"] == pytest.approx(0.08, abs=0.001)
    assert timing.speed(steps, 1, gpu="another GPU", sft_steps=1)["share_of_dense_bf16_peak"] is None


def sft_setting(name):
    """Return a configuration's SFT micro-batch, accumulation steps and gradient checkpointing."""
    model = sys.modules["config"].MODELS[name]
    return model.sft_batch_size, model.sft_grad_accum, model.sft_gradient_checkpointing


def test_8b_sft_takes_the_picked_setting_and_the_smaller_models_keep_theirs(timing):
    picked = {name: sft_setting(name) for name in ("qwen3-0.6b", "qwen3-1.7b", "qwen3-8b")}
    assert picked == {"qwen3-0.6b": (8, 8, True), "qwen3-1.7b": (8, 8, True), "qwen3-8b": (2, 32, False)}
