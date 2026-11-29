"""Unit tests for Experiment 2 training metrics, hardness check, and SFT publisher (no torch or network)."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import audit_dpo.config
from experiment_02_label_swap import bundle, config, hardness, publish_sft


def _load_training_module(name: str):
    """Import a pure-Python module from experiment_02_label_swap/training/ without adding it to sys.path."""
    path = config.TRAINING / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_training_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pair_metrics_computes_summary_and_kl_by_length():
    pm = _load_training_module("pair_metrics")
    records = [
        {
            "prompt_id": f"p{i:02d}",
            "step": i,
            "dpo_loss": 0.2 + 0.05 * i,
            "policy_chosen_logp": -10.0 - i,
            "policy_rejected_logp": -12.0 - 1.5 * i,
            "ref_chosen_logp": -11.0 - i,
            "ref_rejected_logp": -11.5 - 1.5 * i,
            "chosen_reward": 0.1 * (1.0),
            "rejected_reward": 0.1 * (-0.5),
            "chosen_tokens": 20 + 10 * i,
            "rejected_tokens": 20 + 10 * i,
        }
        for i in range(20)
    ]
    df = pm.pair_dataframe(records)
    assert list(df.columns) == pm.PAIR_COLUMNS
    assert len(df) == 20
    summary = pm.summarize_val_pairs(df, curve=[{"step": 10, "eval_loss": 0.5}], beta=0.1)
    assert summary["n_pairs"] == 20
    assert summary["reward_accuracy"] == 1.0
    assert summary["length_norm_accuracy"] == 1.0
    assert summary["chosen_perplexity"] > 1.0 and summary["ref_chosen_perplexity"] > 1.0
    assert summary["chosen_drop_rate"] == 0.0 and summary["ideal_update_rate"] == 1.0
    assert summary["brier_score"] < 0.25 and summary["mean_k3_chosen_per_tok"] >= 0.0
    assert len(summary["kl_by_length"]) == 10
    assert summary["kl_by_length"][0]["tokens_max"] < summary["kl_by_length"][-1]["tokens_min"]
    assert "chosen_perplexity" in summary["kl_by_length"][0]
    assert summary["eval_curve"] == [{"step": 10, "eval_loss": 0.5}]


def test_extra_batch_metrics_computes_perplexity_displacement_and_length_norm():
    pm = _load_training_module("pair_metrics")
    rows = [
        {
            "prompt_id": "p0",
            "step": 1,
            "dpo_loss": 0.4,
            "policy_chosen_logp": -20.0,
            "policy_rejected_logp": -30.0,
            "ref_chosen_logp": -18.0,
            "ref_rejected_logp": -25.0,
            "chosen_reward": -0.2,
            "rejected_reward": -0.5,
            "margin": 0.3,
            "chosen_tokens": 20,
            "rejected_tokens": 10,
        },
        {
            "prompt_id": "p1",
            "step": 1,
            "dpo_loss": 1.6,
            "policy_chosen_logp": -10.0,
            "policy_rejected_logp": -12.0,
            "ref_chosen_logp": -12.0,
            "ref_rejected_logp": -10.0,
            "chosen_reward": 0.2,
            "rejected_reward": -0.2,
            "margin": -0.4,
            "chosen_tokens": 10,
            "rejected_tokens": 20,
        },
    ]
    m = pm.extra_batch_metrics(rows, prefix="eval_", beta=0.1)
    assert m["eval_perplexity/chosen"] == pytest.approx(math.exp(30.0 / 30.0))
    assert m["eval_displacement/chosen_drop_rate"] == pytest.approx(0.5)
    assert m["eval_displacement/both_drop_rate"] == pytest.approx(0.5)
    assert m["eval_displacement/ideal_update_rate"] == pytest.approx(0.5)
    assert m["eval_loss/extreme_loss_frac"] == pytest.approx(0.5)
    assert m["eval_loss/disagree_frac"] == pytest.approx(0.5)
    assert m["eval_kl/k3_chosen_per_tok"] >= 0.0
    assert m["eval_kl/k3_rejected_per_tok"] >= 0.0
    assert "eval_rewards/margin_per_tok" in m and "eval_rewards/length_norm_accuracy" in m


def test_health_metrics_tracker_enriches_sft_and_dpo_logs():
    pm = _load_training_module("pair_metrics")
    sft_t = pm.HealthMetricsTracker(mode="sft", base_lr=2e-5, max_grad_norm=1.0, gpu_mem_fn=lambda: {"sys/g": 1.0})
    tr = {"loss": 1.5, "entropy": 2.0, "mean_token_accuracy": 0.7, "grad_norm": 2.5, "learning_rate": 1e-5}
    sft_t.enrich(tr, step=5)
    assert tr["perplexity"] == pytest.approx(math.exp(1.5))
    assert tr["nll_over_entropy"] == pytest.approx(0.75)
    assert tr["token_error_rate"] == pytest.approx(0.3)
    assert tr["opt/grad_clipped"] == 1.0 and tr["opt/lr_fraction"] == pytest.approx(0.5)
    assert tr["sys/g"] == 1.0
    ev = {"eval_loss": 1.7, "eval_entropy": 2.0, "eval_mean_token_accuracy": 0.65}
    sft_t.enrich(ev, step=5)
    assert ev["eval_perplexity"] == pytest.approx(math.exp(1.7))
    assert ev["eval_loss_minus_train_loss"] == pytest.approx(0.2)
    assert ev["eval_acc_gap"] == pytest.approx(0.05)

    dpo_t = pm.HealthMetricsTracker(mode="dpo", base_lr=5e-6)
    d_tr = {"loss": 0.6, "rewards/accuracies": 0.7, "rewards/margins": 0.5, "grad_norm": 0.4, "learning_rate": 5e-6}
    dpo_t.enrich(d_tr, step=5)
    assert d_tr["opt/grad_clipped"] == 0.0
    d_ev = {"eval_loss": 0.65, "eval_rewards/accuracies": 0.6, "eval_rewards/margins": 0.3}
    dpo_t.enrich(d_ev, step=5)
    assert d_ev["eval_loss_minus_train_loss"] == pytest.approx(0.05)
    assert d_ev["eval_acc_gap"] == pytest.approx(0.1)
    assert d_ev["eval_margin_gap"] == pytest.approx(0.2)


def test_hardness_compare_losses_measures_perfect_and_inverse_order():
    n = 10
    ref = pd.DataFrame(
        {
            "prompt_id": [f"p{i}" for i in range(n)],
            "ref_loss": np.linspace(0.1, 1.0, n),
            "in_h50": [i >= 5 for i in range(n)],
            "slice": [audit_dpo.config.E20 if i < 2 else audit_dpo.config.H50 for i in range(n)],
            "lc": [100 + 20 * i for i in range(n)],
            "lr": [100 + 10 * i for i in range(n)],
        }
    )
    model = pd.DataFrame(
        {
            "prompt_id": ref["prompt_id"],
            "dpo_loss": np.linspace(0.2, 2.0, n),
            "margin": np.linspace(2.0, -2.0, n),
            "chosen_tokens": [50] * n,
            "rejected_tokens": [50] * n,
        }
    )
    stats = hardness.compare_losses(model, ref)
    assert stats["n_matched"] == n
    assert stats["spearman_vs_ref_loss"] == 1.0
    assert stats["hard50_overlap"] == 1.0
    assert stats["easy20_overlap"] == 1.0


def test_training_config_pins_valid_40_char_shas():
    tcfg = _load_training_module("config")
    assert len(tcfg.BASE_MODEL_REVISION) == 40
    assert len(tcfg.SFT_DATASET_REVISION) == 40
    assert tcfg.SEEDS == (42,)
    assert tcfg.ENABLE_THINKING is False


def test_publish_sft_builds_card_and_uploads(tmp_path, monkeypatch):
    run = tmp_path / "sft"
    (run / "model").mkdir(parents=True)
    (run / "model" / "config.json").write_text("{}\n", encoding="utf-8")
    (run / "manifest.json").write_text(
        json.dumps({"base_model": "Qwen/Qwen3-0.6B-Base", "n_train": 100, "seed": 42}), encoding="utf-8"
    )
    token_file = tmp_path / "hf_token"
    token_file.write_text("fake-token\n", encoding="utf-8")
    monkeypatch.setattr(audit_dpo.config, "HF_TOKEN_FILE", str(token_file))

    calls = []

    class FakeApi:
        def __init__(self, token: str) -> None:
            calls.append(("init", token))

        def create_repo(self, repo_id: str, **kwargs: object) -> None:
            calls.append(("create_repo", repo_id, kwargs["repo_type"]))

        def upload_folder(self, folder_path: str, repo_id: str, **kwargs: object):
            calls.append(("upload_folder", Path(folder_path).name, repo_id))
            return type("Commit", (), {"oid": "deadbeef" * 5})()

    monkeypatch.setattr(publish_sft, "HfApi", FakeApi)
    oid = publish_sft.publish_checkpoint(run, repo_name="qwen3-0.6b-sft")
    assert oid == "deadbeef" * 5
    assert ("create_repo", "auditdpo/qwen3-0.6b-sft", "model") in calls
    assert "AutoModelForCausalLM.from_pretrained" in (run / "model" / "README.md").read_text(encoding="utf-8")


def test_training_files_include_all_expected_bundle_scripts():
    files = bundle.training_files()
    expected = {
        "README.md",
        "requirements.txt",
        "config.py",
        "common.py",
        "pair_metrics.py",
        "pair_dpo.py",
        "sft.py",
        "dpo.py",
        "two_fold_hardness.py",
        "smoke_test.py",
        "run_all.py",
        "run_and_stop.sh",
    }
    assert expected <= set(files)
