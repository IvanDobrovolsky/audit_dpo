"""Tests of pipeline.py: Metaflow builds the flow's graph in the study's order and checks its parameters first."""

import re
import subprocess
import sys

import pytest

STEPS = ["start", "data", "gpu", "judge", "score", "analysis", "figures", "end"]


@pytest.mark.skipif(sys.platform == "win32", reason="Metaflow runs on macOS and Linux only")
def test_metaflow_builds_the_flow_with_the_study_s_steps_in_order(tmp_path):
    shown = subprocess.run(
        [sys.executable, "-m", "audit_dpo.pipeline", "show"], capture_output=True, text=True, cwd=tmp_path, check=True
    )
    assert re.findall(r"^Step (\w+)$", shown.stdout, flags=re.MULTILINE) == STEPS
    assert re.findall(r"=> (\w+)", shown.stdout) == STEPS[1:]


@pytest.mark.skipif(sys.platform == "win32", reason="Metaflow runs on macOS and Linux only")
@pytest.mark.parametrize(
    "args,why",
    [
        (["--methods", "confirmed_dpo"], "--methods only with them"),
        (["--host", "root@203.0.113.7:22", "--gpu-config", "qwen3-0.6b"], "is not one of qwen3-1.7b's"),
    ],
)
def test_methods_without_a_host_or_another_model_s_configuration_stop_the_flow_before_any_work(tmp_path, args, why):
    flow = [sys.executable, "-m", "audit_dpo.pipeline", "run", *args]
    ran = subprocess.run(flow, capture_output=True, text=True, cwd=tmp_path)
    assert ran.returncode != 0 and why in ran.stdout + ran.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="Metaflow runs on macOS and Linux only")
@pytest.mark.parametrize(
    "model,host,gpu_config,methods",
    [("qwen3-0.6b", "", "", ""), ("qwen3-0.6b", "root@203.0.113.7:22", "qwen3-0.6b", "confirmed_dpo")],
)
@pytest.mark.filterwarnings("ignore:The _yaml extension module:DeprecationWarning")  # Metaflow's own import
def test_a_model_alone_or_with_a_host_running_one_of_its_configurations_passes_the_check(
    model, host, gpu_config, methods
):
    import audit_dpo.pipeline  # here, past the skip: the flow runs on macOS and Linux only

    audit_dpo.pipeline.check(model, host, gpu_config, methods)
