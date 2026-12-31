"""Tests of pipeline.py: Metaflow builds the flow's graph in the study's order and checks its parameters first."""

import re
import subprocess
import sys

import pytest

from audit_dpo.eval import jobs

STEPS = ["start", "data", "gpu", "judge", "score", "analysis", "figures", "publish", "dashboard", "end"]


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
    model, host, gpu_config, methods, confirmed_unpinned
):
    import audit_dpo.pipeline  # here, past the skip: the flow runs on macOS and Linux only

    audit_dpo.pipeline.check(model, host, gpu_config, methods)


@pytest.mark.skipif(sys.platform == "win32", reason="Metaflow runs on macOS and Linux only")
@pytest.mark.parametrize(
    "gpu_config,methods,why",
    [
        ("qwen3-0.6b", "sft", r"\['sft'\] are not qwen3-0.6b's DPO methods"),
        ("qwen3-0.6b", "confirmed_dpo full_dpo", r"qwen3-0.6b's \['full_dpo'\] are published"),
        ("qwen3-0.6b-x", "", "name one configuration"),
    ],
)
@pytest.mark.filterwarnings("ignore:The _yaml extension module:DeprecationWarning")
def test_a_method_not_the_model_s_or_published_or_an_unknown_configuration_stops_before_any_work(
    gpu_config, methods, why, confirmed_unpinned
):
    import audit_dpo.pipeline

    with pytest.raises(SystemExit, match=why):
        audit_dpo.pipeline.check("qwen3-0.6b", "root@203.0.113.7:22", gpu_config, methods)


def answered(root, run, lines):
    """Write a run's replies under root."""
    path = root / run / "generations.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(lines)


@pytest.mark.skipif(sys.platform == "win32", reason="Metaflow runs on macOS and Linux only")
@pytest.mark.filterwarnings("ignore:The _yaml extension module:DeprecationWarning")
def test_the_host_s_replies_must_have_all_their_items_and_every_method_named_its_replies(monkeypatch, tmp_path):
    import audit_dpo.pipeline

    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    answered(tmp_path, "qwen3-0.6b/confirmed_dpo/seed42", "")
    with pytest.raises(SystemExit, match="lacks items"):
        audit_dpo.pipeline.check_collected("qwen3-0.6b", "", ["qwen3-0.6b/confirmed_dpo/seed42/generations.jsonl"])
    with pytest.raises(SystemExit, match=r"no replies for \['confirmedflipped_dpo/seed42'\]"):
        audit_dpo.pipeline.check_collected("qwen3-0.6b", "confirmed_dpo confirmedflipped_dpo", [])


@pytest.mark.skipif(sys.platform == "win32", reason="Metaflow runs on macOS and Linux only")
@pytest.mark.filterwarnings("ignore:The _yaml extension module:DeprecationWarning")
def test_a_model_is_published_only_with_every_run_s_replies_and_no_call_owed(monkeypatch, tmp_path):
    import audit_dpo.pipeline

    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path)
    runs = {f"qwen3-0.6b/{arm}/seed42": ("qwen3-0.6b", arm, 42) for arm in ("sft", "full_dpo")}
    monkeypatch.setattr(jobs, "expected_runs", lambda: runs | {"qwen3-1.7b/sft/seed42": ("qwen3-1.7b", "sft", 42)})
    answered(tmp_path, "qwen3-0.6b/sft/seed42", "")
    with pytest.raises(SystemExit, match=r"without replies: \['qwen3-0.6b/full_dpo/seed42'\], calls owed: 0"):
        audit_dpo.pipeline.check_publishable("qwen3-0.6b", {"to_send": 0})
    answered(tmp_path, "qwen3-0.6b/full_dpo/seed42", "")
    with pytest.raises(SystemExit, match="without replies: none, calls owed: 1,200"):
        audit_dpo.pipeline.check_publishable("qwen3-0.6b", {"to_send": 1200})
    audit_dpo.pipeline.check_publishable("qwen3-0.6b", {"to_send": 0})  # the other model's runs do not count
