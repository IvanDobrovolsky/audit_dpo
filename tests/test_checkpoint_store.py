"""Tests of the 8B spot runs, which go on from a lost host: their configurations, checkpoint_store.py and resuming."""

import dataclasses
import json
import shutil
import sys
import threading
import types

import pytest
from training_loader import load_training_module

from audit_dpo.train import config

NAMES = ("AutoModelForCausalLM", "AutoTokenizer", "PreTrainedModel", "PreTrainedTokenizerBase", "TrainerCallback")


def _store(tmp_path, monkeypatch, model="qwen3-8b"):
    """Load checkpoint_store.py with the real common.py, for a model, its outputs under tmp_path and a token file."""
    monkeypatch.setattr(sys, "argv", ["sft.py", model])
    tcfg = load_training_module("config")
    monkeypatch.setattr(tcfg, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(tcfg, "HF_TOKEN_FILE", str(tmp_path / "hf"))
    (tmp_path / "hf").write_text("not a token\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "config", tcfg)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(**dict.fromkeys(NAMES, object)))
    monkeypatch.setitem(sys.modules, "pair_metrics", types.SimpleNamespace(HealthMetricsTracker=object))
    common = load_training_module("common")
    monkeypatch.setitem(sys.modules, "common", common)
    return common, load_training_module("checkpoint_store")


class FakeHub:
    """A Hub client recording each call, holding the files ``files`` names."""

    def __init__(self, calls, files):
        self.calls, self.files = calls, files

    def __call__(self, token):
        self.calls.append(("token", token))
        return self

    def create_repo(self, repo_id, **kwargs):
        self.calls.append(("create_repo", repo_id, kwargs["private"]))

    def upload_folder(self, **kwargs):
        self.calls.append(("upload_folder", kwargs["path_in_repo"], kwargs["delete_patterns"], kwargs["folder_path"]))

    def super_squash_history(self, repo_id):
        self.calls.append(("squash", repo_id))

    def repo_exists(self, repo_id):
        return bool(self.files)

    def list_repo_files(self, repo_id):
        return self.files


def test_a_checkpoint_is_asked_for_every_save_minutes_and_one_copy_runs_at_a_time(tmp_path, monkeypatch, caplog):
    _, store = _store(tmp_path, monkeypatch)
    monkeypatch.setattr(store.config, "COPY_CHECKPOINTS", True)  # a spot host's setting
    now, release, copied = [0.0], threading.Event(), []
    monkeypatch.setattr(store, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(store, "copy", lambda checkpoint, folder: (release.wait(5), copied.append(checkpoint.name)))
    folder = tmp_path / "out" / "qwen3-8b" / "sft" / "seed42"
    callback = store.CheckpointStore(folder)
    control, args = types.SimpleNamespace(should_save=False), types.SimpleNamespace(output_dir=str(tmp_path / "tmp"))
    now[0] = 29 * 60
    callback.on_step_end(args, None, control)
    assert not control.should_save
    now[0] = 30 * 60
    callback.on_step_end(args, None, control)
    assert control.should_save
    callback.on_save(args, types.SimpleNamespace(global_step=120), control)
    callback.on_save(args, types.SimpleNamespace(global_step=240), control)  # while the copy of 120 runs
    assert "checkpoint-240 stays on the host only" in caplog.text
    release.set()
    callback.on_train_end(args, None, control)
    assert copied == ["checkpoint-120"]


def test_with_copies_off_each_checkpoint_is_still_saved_on_time_and_stays_on_the_host(tmp_path, monkeypatch):
    _, store = _store(tmp_path, monkeypatch)
    assert not store.config.COPY_CHECKPOINTS  # qwen3-8b's
    now, copied = [0.0], []
    monkeypatch.setattr(store, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(store, "copy", lambda checkpoint, folder: copied.append(checkpoint.name))
    callback = store.CheckpointStore(tmp_path / "out" / "qwen3-8b" / "full_dpo" / "seed42")
    control, args = types.SimpleNamespace(should_save=False), types.SimpleNamespace(output_dir=str(tmp_path / "tmp"))
    for minutes, step in ((30, 72), (60, 145)):
        now[0] = (minutes - 1) * 60
        callback.on_step_end(args, None, control)
        assert not control.should_save  # 30 minutes from the start, then from each save
        now[0] = minutes * 60
        callback.on_step_end(args, None, control)
        assert control.should_save
        control.should_save = False
        callback.on_save(args, types.SimpleNamespace(global_step=step), control)
    callback.on_train_end(args, None, control)
    assert copied == [] and callback.copying is None


def test_a_copy_replaces_the_run_s_folder_in_one_commit_then_squashes_and_records_the_step(tmp_path, monkeypatch):
    _, store = _store(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(store, "HfApi", FakeHub(calls, []))
    folder = tmp_path / "out" / "qwen3-8b" / "full_dpo" / "seed42"
    checkpoint = folder / "trainer_tmp" / "checkpoint-150"
    store.copy(checkpoint, folder)
    assert store.REPO == "auditdpo/qwen3-8b-checkpoints"
    assert calls == [
        ("token", "not a token"),
        ("create_repo", store.REPO, False),
        ("upload_folder", "full_dpo/seed42", "*", str(checkpoint)),
        ("squash", store.REPO),
    ]
    stored = json.loads((folder / "stored.json").read_text(encoding="utf-8"))
    assert (stored["repo"], stored["step"]) == (store.REPO, 150)


def test_a_new_host_fetches_the_run_s_checkpoint_and_a_host_with_a_whole_one_keeps_it(tmp_path, monkeypatch):
    common, store = _store(tmp_path, monkeypatch)
    files = ["sft/seed42/trainer_state.json", "sft/seed42/model.safetensors", "full_dpo/seed42/trainer_state.json"]
    monkeypatch.setattr(store, "HfApi", FakeHub([], files))
    downloads = []

    def download(repo, allow_patterns, local_dir, token):
        downloads.append((repo, allow_patterns))
        (local_dir / "sft" / "seed42").mkdir(parents=True)
        (local_dir / "sft" / "seed42" / "trainer_state.json").write_text('{"global_step": 120}', encoding="utf-8")
        (local_dir / ".cache").mkdir()

    monkeypatch.setattr(store, "snapshot_download", download)
    folder = tmp_path / "out" / "qwen3-8b" / "sft" / "seed42"
    (folder / "trainer_tmp" / "checkpoint-150").mkdir(parents=True)  # a save the lost host did not finish
    store.fetch(folder)
    assert downloads == [(store.REPO, "sft/seed42/*")]
    assert sorted(p.name for p in (folder / "trainer_tmp").iterdir()) == ["checkpoint-120", "checkpoint-150"]
    assert common.latest_checkpoint(folder / "trainer_tmp") == str(folder / "trainer_tmp" / "checkpoint-120")
    store.fetch(folder)
    assert len(downloads) == 1  # the host has a whole checkpoint now
    other = tmp_path / "out" / "qwen3-8b" / "selective_dpo" / "seed42"
    store.fetch(other)  # the store holds none of it
    assert len(downloads) == 1 and not (other / "trainer_tmp").exists()


def test_a_configuration_without_save_minutes_logs_its_run_and_copies_nothing(tmp_path, monkeypatch):
    _, store = _store(tmp_path, monkeypatch, model="qwen3-1.7b")
    monkeypatch.setattr(store, "HfApi", None)  # any Hub call fails
    [log] = store.callbacks(tmp_path / "out" / "qwen3-1.7b" / "sft" / "seed42")
    assert type(log).__name__ == "JsonlLogCallback"
    _, store = _store(tmp_path, monkeypatch)
    monkeypatch.setattr(store, "HfApi", FakeHub([], []))
    assert [type(c).__name__ for c in store.callbacks(tmp_path / "x" / "seed42")] == [
        "JsonlLogCallback",
        "CheckpointStore",
    ]


def test_a_resumed_run_s_log_keeps_only_its_whole_lines_before_the_checkpoint(tmp_path, monkeypatch):
    common, _ = _store(tmp_path, monkeypatch)
    folder = tmp_path / "out" / "qwen3-8b" / "full_dpo" / "seed42"
    log = folder / "train_log.jsonl"
    lines = [json.dumps({"step": step, "loss": 0.69}) for step in (1, 120, 121, 130)]
    checkpoint = folder / "trainer_tmp" / "checkpoint-120"
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")
    log.write_text("\n".join(lines) + '\n{"step": 13', encoding="utf-8")  # copied while a line was written
    assert common.resume_point(folder) == str(checkpoint)
    assert log.read_text(encoding="utf-8") == "\n".join(lines[:2]) + "\n"
    shutil.rmtree(folder / "trainer_tmp")
    assert common.resume_point(folder) is None
    assert log.read_text(encoding="utf-8") == ""  # the run begins again


def test_a_new_host_given_a_lost_host_s_sft_run_trains_from_its_upload_or_trains_it_again(tmp_path, monkeypatch):
    common, _ = _store(tmp_path, monkeypatch)
    monkeypatch.setattr(sys.modules["config"], "SFT_MODEL_REPO", "")  # not pinned yet
    folder = common.run_dir("sft", 42)
    common.write_json(folder / "done.json", {})
    assert not common.trained(folder)  # marked done, but its weights stayed on the lost host
    with pytest.raises(SystemExit, match="SFT checkpoint missing"):
        common.sft_model_source(42)
    common.write_json(folder / "published.json", {"repo": "auditdpo/qwen3-8b-sft", "revision": "c" * 40})
    assert common.trained(folder)
    assert common.sft_model_source(42) == ("auditdpo/qwen3-8b-sft", "c" * 40)


def test_the_8b_runs_train_on_a_b200_saving_every_30_minutes_and_another_configuration_answers_with_them(
    monkeypatch,
):
    monkeypatch.setattr(sys, "argv", ["run_all.py", "qwen3-8b"])
    tcfg = load_training_module("config")
    eight, replies = tcfg.MODELS["qwen3-8b"], tcfg.MODELS["qwen3-8b-replies"]
    assert eight.stages == ("sft", "publish_sft", "ref_cache", "dpo") and eight.arm_stages == ("ref_cache", "dpo")
    assert all((config.GPU / f"{stage}.py").is_file() for stage in eight.stages)
    assert (eight.sft_batch_size * eight.sft_grad_accum, eight.dpo_batch_size * eight.dpo_grad_accum) == (64, 128)
    assert (eight.save_minutes, eight.copy_checkpoints, eight.sft_save_steps, eight.dpo_save_steps) == (30, False, 0, 0)
    assert (eight.base_model, len(eight.base_model_revision), eight.dpo_gpu) == (
        "Qwen/Qwen3-8B-Base",
        40,
        "NVIDIA B200",
    )
    runs = {"stages": ("generate",), "arm_stages": ("generate",)}
    runs["gen_benchmarks"] = ("alpaca_eval", "mt_bench", "arena_hard")
    assert [getattr(replies, name) for name in runs] == list(runs.values())
    assert dataclasses.replace(replies, **{name: getattr(eight, name) for name in runs}) == eight
    assert (tcfg.MODEL_SLUG, tcfg.SAVE_MINUTES, tcfg.COPY_CHECKPOINTS) == ("qwen3-8b", 30, False)
    assert [name for name, model in tcfg.MODELS.items() if model.save_minutes] == ["qwen3-8b", "qwen3-8b-replies"]


def test_publish_sft_records_its_commit_once_for_the_laptop_to_pin(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["publish_sft.py", "qwen3-8b"])
    monkeypatch.setitem(sys.modules, "config", load_training_module("config"))
    folder = tmp_path / "qwen3-8b" / "sft" / "seed42"
    write = lambda path, payload: path.write_text(json.dumps(payload), encoding="utf-8")  # noqa: E731
    monkeypatch.setitem(sys.modules, "common", types.SimpleNamespace(run_dir=lambda m, s: folder, write_json=write))
    ps = load_training_module("publish_sft")
    published = []
    monkeypatch.setattr(ps, "publish", lambda run, repo_id: published.append((run, repo_id)) or "c" * 40)
    folder.mkdir(parents=True)
    ps.main()
    ps.main()  # a host given the outputs of the host that published it
    assert published == [(folder, "auditdpo/qwen3-8b-sft")]
    url = f"https://huggingface.co/auditdpo/qwen3-8b-sft/tree/{'c' * 40}"
    record = {"repo": "auditdpo/qwen3-8b-sft", "revision": "c" * 40, "url": url}
    assert json.loads((folder / "published.json").read_text(encoding="utf-8")) == record
