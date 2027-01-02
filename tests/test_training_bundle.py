"""Unit tests for the GPU code's training metrics, configs, bundle and SFT publisher (no torch or network)."""

import dataclasses
import json
import math
import sys
import types
from pathlib import Path

import pandas as pd
import pytest
from training_loader import load_training_module

import audit_dpo.config
from audit_dpo.train import bundle, config


def test_pair_metrics_computes_summary_and_kl_by_length():
    pm = load_training_module("pair_metrics")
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
    pm = load_training_module("pair_metrics")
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
    pm = load_training_module("pair_metrics")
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


def test_check_one_row_per_pair_stops_on_missing_duplicated_or_unknown_pairs():
    pm = load_training_module("pair_metrics")
    ids = ["p0", "p1", "p2"]
    pm.check_one_row_per_pair(pd.DataFrame({"prompt_id": ["p2", "p0", "p1"]}), ids, "ok")
    for rows in (["p0", "p1"], ["p0", "p1", "p1", "p2"], ["p0", "p1", "p2", "p9"]):
        with pytest.raises(SystemExit, match="rows for 3 pairs"):
            pm.check_one_row_per_pair(pd.DataFrame({"prompt_id": rows}), ids, "bad")


def _load_benchmarks(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["generate.py", "qwen3-1.7b"])
    monkeypatch.setitem(sys.modules, "config", load_training_module("config"))
    return load_training_module("benchmarks")


def test_cut_at_stop_keeps_the_reply_before_the_first_stop_token_and_says_why_it_ended(monkeypatch):
    bench = _load_benchmarks(monkeypatch)
    assert bench.cut_at_stop([5, 6, 151645, 151643, 151643], {151645, 151643}) == ([5, 6], "stop")
    assert bench.cut_at_stop([151643], {151645, 151643}) == ([], "stop")
    assert bench.cut_at_stop([5, 6, 7], {151645, 151643}) == ([5, 6, 7], "length")


def test_benchmark_items_keep_fastchat_ids_both_mt_bench_turns_and_arena_hard_ids(monkeypatch):
    bench = _load_benchmarks(monkeypatch)
    lines = [json.dumps({"question_id": 81, "category": "writing", "turns": ["Write.", "Rewrite."]}), ""]
    assert bench.mt_bench_items(lines) == [
        {"benchmark": "mt_bench", "prompt_id": "mt_81", "category": "writing", "turns": ["Write.", "Rewrite."]}
    ]
    arena = pd.DataFrame(
        {"question_id": ["q1"], "category": ["arena-hard-v0.1"], "cluster": ["c"], "turns": [[{"content": "Hi"}]]}
    )
    assert bench.arena_hard_items(arena)[0] == {
        "benchmark": "arena_hard",
        "prompt_id": "q1",
        "category": "c",
        "turns": ["Hi"],
    }
    assert (
        bench.alpaca_eval_items([{"dataset": "helpful_base", "instruction": "Ask."}])[0]["prompt_id"] == "alpaca_0000"
    )


def test_training_config_pins_valid_40_char_shas(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["sft.py", "qwen3-0.6b"])
    tcfg = load_training_module("config")
    assert len(tcfg.BASE_MODEL_REVISION) == 40
    assert len(tcfg.SFT_DATASET_REVISION) == 40
    assert len(tcfg.ALPACA_EVAL[1]) == len(tcfg.ARENA_HARD[1]) == 40
    pin = audit_dpo.config.INPUTS["alpaca_eval_reference"]  # the reference answers, at the instructions' revision
    assert (pin.repo, pin.revision) == tcfg.ALPACA_EVAL
    assert audit_dpo.config.RAW_INPUTS["mt_bench_questions"].url == tcfg.MT_BENCH_QUESTIONS  # the same 80 questions
    assert len(tcfg.MT_BENCH_QUESTIONS.split("/FastChat/")[1].split("/")[0]) == 40
    assert len(tcfg.MODELS["qwen3-0.6b"].sft_model_revision) == 40
    assert len(tcfg.MODELS["qwen3-1.7b"].sft_model_revision) == 40
    assert all(len(sha) == 40 for sha in tcfg.MODELS["qwen3-1.7b"].dpo_model_revisions.values())
    assert tcfg.SEEDS == (42,)
    assert tcfg.ENABLE_THINKING is False


def test_publish_sft_writes_the_card_and_uploads_only_a_finished_run(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["publish_sft.py", "qwen3-1.7b"])
    tcfg = load_training_module("config")
    monkeypatch.setitem(sys.modules, "config", tcfg)
    monkeypatch.setitem(sys.modules, "common", types.SimpleNamespace(is_done=lambda f: (f / "done.json").exists()))
    ps = load_training_module("publish_sft")
    run = tmp_path / "sft"
    (run / "model").mkdir(parents=True)
    with pytest.raises(SystemExit, match="no finished SFT run"):
        ps.publish(run, "auditdpo/qwen3-1.7b-sft")
    manifest = {"base_model": tcfg.BASE_MODEL, "base_model_revision": tcfg.BASE_MODEL_REVISION, "seed": 42}
    manifest |= {"sft_dataset": tcfg.SFT_DATASET, "sft_dataset_revision": tcfg.SFT_DATASET_REVISION, "n_train": 100}
    manifest |= {"max_length": 1024, "lr": 2e-5, "effective_batch_size": 64, "train_loss": 1.2}
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (run / "done.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(tcfg, "HF_TOKEN_FILE", str(tmp_path / "missing"))
    with pytest.raises(SystemExit, match="put a Hugging Face token"):
        ps.publish(run, "auditdpo/qwen3-1.7b-sft")
    token_file = tmp_path / "hf_token"
    token_file.write_text("fake-token\n", encoding="utf-8")
    monkeypatch.setattr(tcfg, "HF_TOKEN_FILE", str(token_file))
    calls = []

    class FakeApi:
        def __init__(self, token: str) -> None:
            calls.append(("init", token))

        def create_repo(self, repo_id: str, **kwargs: object) -> None:
            calls.append(("create_repo", repo_id, kwargs["repo_type"]))

        def upload_folder(self, folder_path: str, repo_id: str, **kwargs: object) -> object:
            calls.append(("upload_folder", Path(folder_path).name, repo_id))
            return types.SimpleNamespace(oid="deadbeef" * 5)

    monkeypatch.setattr(ps, "HfApi", FakeApi)
    assert ps.publish(run, "auditdpo/qwen3-1.7b-sft") == "deadbeef" * 5
    assert calls == [
        ("init", "fake-token"),
        ("create_repo", "auditdpo/qwen3-1.7b-sft", "model"),
        ("upload_folder", "model", "auditdpo/qwen3-1.7b-sft"),
        ("upload_folder", "sft", "auditdpo/qwen3-1.7b-sft"),
    ]
    card = (run / "model" / "README.md").read_text(encoding="utf-8")
    assert f"`Qwen/Qwen3-1.7B-Base` @ `{tcfg.BASE_MODEL_REVISION}`" in card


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
        "publish_sft.py",
        "publish_dpo.py",
        "benchmarks.py",
        "generate.py",
        "run_and_stop_gcp.sh",
        "run_and_stop_vast.sh",
        "ref_cache.py",
        "checkpoint_store.py",
    }
    assert expected <= set(files)


def test_each_model_has_its_stages_and_the_same_effective_batch_and_a_run_names_one(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_all.py", "qwen3-1.7b"])
    tcfg = load_training_module("config")
    small, large = tcfg.MODELS["qwen3-0.6b"], tcfg.MODELS["qwen3-1.7b"]
    assert large.stages == ("dpo", "two_fold_hardness", "generate")  # its SFT and DPO arms are on Hugging Face
    assert small.stages == ("sft", "dpo", "two_fold_hardness", "generate", "publish_dpo")
    for model in (small, large):
        assert all((config.GPU / f"{stage}.py").is_file() for stage in model.stages)
        assert model.sft_batch_size * model.sft_grad_accum == 64
        assert model.dpo_batch_size * model.dpo_grad_accum == 128  # Selective DPO's batch
        assert len(model.base_model_revision) == 40
    assert large == tcfg.MODEL
    assert ("qwen3-1.7b", 8, large.stages) == (tcfg.MODEL_SLUG, tcfg.SFT_BATCH_SIZE, tcfg.STAGES)
    for argv in (["run_all.py"], ["run_all.py", "qwen3-0.6b", "qwen3-1.7b"], ["run_all.py", "qwen3-7b"]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit, match="name one configuration"):
            load_training_module("config")


@pytest.mark.parametrize("model", ["qwen3-0.6b", "qwen3-1.7b"])
def test_an_arena_hard_configuration_is_its_size_s_model_and_pins_generating_only_arena_hard(monkeypatch, model):
    name = f"{model}-arena-hard"
    monkeypatch.setattr(sys, "argv", ["run_all.py", name])
    tcfg = load_training_module("config")
    base, arena = tcfg.MODELS[model], tcfg.MODELS[name]
    runs = ("stages", "arm_stages", "gen_benchmarks", "extends_published")
    # Every other field is the size's own: the slug, the base model, the SFT and DPO pins and the batch settings.
    assert dataclasses.replace(arena, **{field: getattr(base, field) for field in runs}) == base
    assert [getattr(arena, field) for field in runs] == [("generate",), ("generate",), ("arena_hard",), True]
    assert (name, model) == (tcfg.MODEL_NAME, tcfg.MODEL_SLUG)
    assert tcfg.STAGES == tcfg.ARM_STAGES == ("generate",) and tcfg.GEN_BENCHMARKS == ("arena_hard",)
    assert tcfg.EXTENDS_PUBLISHED
    assert base.arm_stages == ("ref_cache", "dpo", "generate", "publish_dpo")
    assert (base.gen_benchmarks, base.extends_published) == (("alpaca_eval", "mt_bench"), False)
    monkeypatch.setattr(sys, "argv", ["run_all.py", model, name])
    with pytest.raises(SystemExit, match="name one configuration"):
        load_training_module("config")


def _load_publish_dpo(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["publish_dpo.py", "qwen3-0.6b"])
    tcfg = load_training_module("config")
    monkeypatch.setitem(sys.modules, "config", tcfg)
    stub_common = types.SimpleNamespace(
        is_done=lambda f: (f / "done.json").exists(),
        write_json=lambda p, d: (p.parent.mkdir(parents=True, exist_ok=True), p.write_text(json.dumps(d))),
        run_dir=lambda m, s, out_dir=None: (out_dir or tmp_path) / tcfg.MODEL_SLUG / m / f"seed{s}",
    )
    monkeypatch.setitem(sys.modules, "common", stub_common)
    pdpo = load_training_module("publish_dpo")
    calls = []

    class FakeApi:
        def __init__(self, token: str) -> None:
            calls.append(("init", token))

        def create_repo(self, repo_id: str, **kwargs: object) -> None:
            calls.append(("create_repo", repo_id, kwargs["repo_type"], kwargs["private"]))

        def upload_folder(self, folder_path: str, repo_id: str, **kwargs: object) -> object:
            calls.append(("upload_folder", Path(folder_path).name, repo_id, kwargs.get("allow_patterns")))
            return types.SimpleNamespace(oid="abcd1234" * 5)

        def upload_file(self, path_or_fileobj: str, path_in_repo: str, repo_id: str, **kwargs: object) -> object:
            calls.append(("upload_file", Path(path_or_fileobj).name, path_in_repo, repo_id))
            return types.SimpleNamespace(oid="ef567890" * 5)

    monkeypatch.setattr(pdpo, "HfApi", FakeApi)
    return tcfg, pdpo, calls


def test_publish_dpo_uploads_checkpoint_once_then_generations_and_updates_index(tmp_path, monkeypatch):
    tcfg, pdpo, calls = _load_publish_dpo(tmp_path, monkeypatch)
    assert pdpo.repo_id_for_arm("audit_dpo") == "auditdpo/qwen3-0.6b-audit-dpo"
    assert pdpo.repo_id_for_arm("full_dpo", "qwen3-1.7b") == "auditdpo/qwen3-1.7b-full-dpo"
    arm_dir = tmp_path / "qwen3-0.6b" / "audit_dpo" / "seed42"
    (arm_dir / "model").mkdir(parents=True)
    with pytest.raises(SystemExit, match="no finished DPO run"):
        pdpo.publish_arm("audit_dpo", 42, arm_dir, out_dir=tmp_path)

    (arm_dir / "done.json").write_text("{}", encoding="utf-8")
    (arm_dir / "manifest.json").write_text(json.dumps({"method": "audit_dpo", "seed": 42, "n_train": 100}))
    (arm_dir / "val_metrics.json").write_text(json.dumps({"mean_dpo_loss": 0.45, "reward_accuracy": 0.72}))
    monkeypatch.setattr(tcfg, "HF_TOKEN_FILE", str(tmp_path / "missing_token"))
    assert pdpo.maybe_publish_arm("audit_dpo", 42, arm_dir, out_dir=tmp_path) is None

    token_file = tmp_path / "hf_token"
    token_file.write_text("tok-123\n", encoding="utf-8")
    monkeypatch.setattr(tcfg, "HF_TOKEN_FILE", str(token_file))
    repo, rev = pdpo.publish_arm("audit_dpo", 42, arm_dir, out_dir=tmp_path)
    assert (repo, rev) == ("auditdpo/qwen3-0.6b-audit-dpo", "abcd1234" * 5)
    assert "0.72" in (arm_dir / "model" / "README.md").read_text(encoding="utf-8")
    index = json.loads((tmp_path / "qwen3-0.6b" / "checkpoints.json").read_text(encoding="utf-8"))
    assert index["audit_dpo/seed42"]["revision"] == "abcd1234" * 5
    n_after_first = len(calls)

    assert pdpo.publish_arm("audit_dpo", 42, arm_dir, out_dir=tmp_path) == (repo, rev)
    assert len(calls) == n_after_first

    (arm_dir / "generations_done.json").write_text("{}", encoding="utf-8")
    pdpo.publish_arm("audit_dpo", 42, arm_dir, out_dir=tmp_path)
    upload_calls = [c for c in calls[n_after_first:] if c[0] == "upload_folder"]
    assert len(upload_calls) == 1 and upload_calls[0][3] == pdpo.GEN_PATTERNS


def test_publish_dpo_uploads_the_weights_again_when_the_repo_name_changed(tmp_path, monkeypatch):
    tcfg, pdpo, calls = _load_publish_dpo(tmp_path, monkeypatch)
    token_file = tmp_path / "hf_token"
    token_file.write_text("tok\n", encoding="utf-8")
    monkeypatch.setattr(tcfg, "HF_TOKEN_FILE", str(token_file))
    arm_dir = tmp_path / "qwen3-0.6b" / "full_dpo" / "seed42"
    (arm_dir / "model").mkdir(parents=True)
    for name in ("done.json", "generations_done.json"):
        (arm_dir / name).write_text("{}", encoding="utf-8")
    old = {"repo": "auditdpo/qwen3-0.6b-full_dpo-seed42", "revision": "f" * 40, "weights_uploaded": True}
    (arm_dir / "published.json").write_text(json.dumps(old | {"generations_uploaded": True}), encoding="utf-8")
    repo, _ = pdpo.publish_arm("full_dpo", 42, arm_dir, out_dir=tmp_path)
    assert repo == "auditdpo/qwen3-0.6b-full-dpo"
    uploads = [c for c in calls if c[0] == "upload_folder"]
    assert [c[1] for c in uploads] == ["model", "seed42"]  # the weights, then the run logs and replies


def test_publish_sft_extras_uploads_sft_generations_hardness_and_index(tmp_path, monkeypatch):
    tcfg, pdpo, calls = _load_publish_dpo(tmp_path, monkeypatch)
    token_file = tmp_path / "hf_token"
    token_file.write_text("tok-xyz\n", encoding="utf-8")
    monkeypatch.setattr(tcfg, "HF_TOKEN_FILE", str(token_file))
    sft_dir = tmp_path / "qwen3-0.6b" / "sft" / "seed42"
    fold_dir = tmp_path / "qwen3-0.6b" / "hardness_2fold" / "seed42"
    sft_dir.mkdir(parents=True)
    fold_dir.mkdir(parents=True)
    (sft_dir / "generations_done.json").write_text("{}", encoding="utf-8")
    (fold_dir / "done.json").write_text("{}", encoding="utf-8")
    pdpo.publish_sft_extras(42, out_dir=tmp_path)
    assert ("upload_file", "checkpoints.json", "run/checkpoints.json", "auditdpo/qwen3-0.6b-sft") in calls
    index = json.loads((tmp_path / "qwen3-0.6b" / "checkpoints.json").read_text(encoding="utf-8"))
    assert {"sft/seed42", "hardness_2fold/seed42"} <= set(index)


def test_dpo_ordered_methods_puts_full_first_and_selective_second(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["dpo.py", "qwen3-0.6b"])
    tcfg = load_training_module("config")
    monkeypatch.setitem(sys.modules, "config", tcfg)
    for mod in ("common", "pair_metrics", "publish_dpo", "torch", "checkpoint_store"):
        monkeypatch.setitem(sys.modules, mod, types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "pair_dpo", types.SimpleNamespace(PairLoggingDPOTrainer=object))
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(Dataset=object, load_dataset=None))
    dpo_mod = load_training_module("dpo")
    shuffled = ["audit_dpo", "len50_dpo", "selective_dpo", "rand50_dpo", "full_dpo", "easylen50_dpo"]
    assert dpo_mod.ordered_methods(shuffled) == [
        "full_dpo",
        "selective_dpo",
        "audit_dpo",
        "len50_dpo",
        "rand50_dpo",
        "easylen50_dpo",
    ]


def test_publish_dpo_creates_every_arm_s_repo_public(tmp_path, monkeypatch):
    tcfg, pdpo, calls = _load_publish_dpo(tmp_path, monkeypatch)
    token_file = tmp_path / "hf_token"
    token_file.write_text("tok\n", encoding="utf-8")
    monkeypatch.setattr(tcfg, "HF_TOKEN_FILE", str(token_file))
    for method in ("full_dpo", "audit_dpo"):
        arm_dir = tmp_path / "qwen3-0.6b" / method / "seed42"
        (arm_dir / "model").mkdir(parents=True)
        (arm_dir / "done.json").write_text("{}", encoding="utf-8")
        pdpo.publish_arm(method, 42, arm_dir, out_dir=tmp_path)
    assert [c for c in calls if c[0] == "create_repo"] == [
        ("create_repo", "auditdpo/qwen3-0.6b-full-dpo", "model", False),
        ("create_repo", "auditdpo/qwen3-0.6b-audit-dpo", "model", False),
    ]


def test_publish_dpo_card_names_a_hub_model_as_base_and_in_its_table_a_local_sft_s_hub_copy_else_its_path(
    tmp_path, monkeypatch
):
    tcfg, pdpo, _ = _load_publish_dpo(tmp_path, monkeypatch)
    local = str(tmp_path / "qwen3-0.6b" / "sft" / "seed42" / "model")
    card = pdpo.arm_model_card({"sft_source": local, "method": "full_dpo"}, {}, "auditdpo/qwen3-0.6b-full-dpo")
    assert "base_model: auditdpo/qwen3-0.6b-sft\n" in card and f"| `{local}` @ `local` |" in card
    published, rev = tmp_path / "published" / "sft" / "seed42", "c" * 40
    published.mkdir(parents=True)
    (published / "published.json").write_text(json.dumps({"repo": "auditdpo/other-sft", "revision": rev}))
    card = pdpo.arm_model_card({"sft_source": str(published / "model"), "sft_revision": None}, {}, "repo")
    assert "base_model: auditdpo/other-sft\n" in card and f"| `auditdpo/other-sft` @ `{rev}` |" in card
    hub = pdpo.arm_model_card({"sft_source": "auditdpo/qwen3-0.6b-sft", "sft_revision": "abc"}, {}, "repo")
    assert "base_model: auditdpo/qwen3-0.6b-sft\n" in hub and "`auditdpo/qwen3-0.6b-sft` @ `abc`" in hub
    monkeypatch.setattr(tcfg, "SFT_MODEL_REPO", "")
    assert "base_model: Qwen/Qwen3-0.6B-Base\n" in pdpo.arm_model_card({"sft_source": local}, {}, "repo")


def _load_dpo_with_publish_stubs(monkeypatch, events):
    monkeypatch.setattr(sys, "argv", ["dpo.py", "qwen3-0.6b"])
    monkeypatch.setitem(sys.modules, "config", load_training_module("config"))
    stubs = {
        "common": types.SimpleNamespace(
            write_json=lambda path, payload: events.append(("write_json", path.name, payload["checkpoint_hf_repo"])),
            runtime_metadata=lambda seed, manifest: manifest,
        ),
        "pair_dpo": types.SimpleNamespace(PairLoggingDPOTrainer=object),
        "publish_dpo": types.SimpleNamespace(maybe_publish_arm=None),
        "pair_metrics": types.SimpleNamespace(),
        "torch": types.SimpleNamespace(),
        "datasets": types.SimpleNamespace(Dataset=object, load_dataset=None),
        "checkpoint_store": types.SimpleNamespace(),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    return load_training_module("dpo"), stubs


def test_dpo_logs_a_failed_upload_and_goes_on(tmp_path, monkeypatch, caplog):
    events = []
    dpo_mod, stubs = _load_dpo_with_publish_stubs(monkeypatch, events)

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("503 from the Hub")

    stubs["publish_dpo"].maybe_publish_arm = fail
    dpo_mod._publish("audit_dpo", 42, tmp_path, {}, out_dir=tmp_path, publish=True)
    assert events == []
    assert "audit_dpo seed42" in caplog.text and "503 from the Hub" in caplog.text
    stubs["publish_dpo"].maybe_publish_arm = lambda *args, **kwargs: ("auditdpo/qwen3-0.6b-full-dpo", "abc")
    dpo_mod._publish("full_dpo", 42, tmp_path, {}, out_dir=tmp_path, publish=True)
    assert events == [("write_json", "manifest.json", "auditdpo/qwen3-0.6b-full-dpo")]
