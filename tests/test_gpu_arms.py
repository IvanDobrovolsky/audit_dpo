"""Tests of training only named methods on a GPU host: run_all, dpo, ref_cache and publish_dpo, without torch or network."""

import json
import logging
import sys
import types
from pathlib import Path

import pandas as pd
import pytest
from training_loader import load_training_module

from audit_dpo.train import bundle, config

SIX = ["full_dpo", "selective_dpo", "audit_dpo", "rand50_dpo", "len50_dpo", "easylen50_dpo"]
POINTER = {
    "repo": "auditdpo/train",
    "revision": "r1",
    "methods": {
        "qwen3-0.6b": SIX,
        "qwen3-1.7b": [*SIX, "confirmed_dpo", "confirmedflipped_dpo"],
        "qwen3-8b": ["full_dpo", "selective_dpo", "audit_dpo"],
    },
}
SFT = ("auditdpo/qwen3-1.7b-sft", "416063e281b929eddc7b53f4b3b2fe2b355c4eda")


def _common(**stubs):
    """Return a stand-in for common.py with the pointer, its methods and the given functions; no check stops."""
    pick = lambda pointer: pointer["methods"][sys.argv[1]]  # noqa: E731
    base = {"load_dataset_pointer": lambda: POINTER, "model_methods": pick, "check_methods": lambda script, named: None}
    return types.SimpleNamespace(**(base | {"setup_logging": lambda: None} | stubs))


def _load(script, monkeypatch, argv, stubs, tcfg=None):
    """Load a host script with the host's config for argv (or the one given) and stand-ins for its other modules."""
    monkeypatch.setattr(sys, "argv", [f"{script}.py", *argv])
    tcfg = tcfg or load_training_module("config")
    monkeypatch.setitem(sys.modules, "config", tcfg)
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    return tcfg, load_training_module(script)


def _real_common(tmp_path, monkeypatch, argv, *, token):
    """Load the real common.py with the config for argv, its outputs and dataset.json under tmp_path, and the token."""
    monkeypatch.setattr(sys, "argv", ["common.py", *argv])
    tcfg = load_training_module("config")
    monkeypatch.setattr(tcfg, "OUT_DIR", tmp_path)
    monkeypatch.setattr(tcfg, "HF_TOKEN_FILE", str(tmp_path / "hf"))
    monkeypatch.setattr(tcfg, "DATASET_POINTER", tmp_path / "dataset.json")
    (tmp_path / "dataset.json").write_text(json.dumps(POINTER), encoding="utf-8")
    if token:
        (tmp_path / "hf").write_text("not a token\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "config", tcfg)
    names = ("AutoModelForCausalLM", "AutoTokenizer", "PreTrainedModel", "PreTrainedTokenizerBase", "TrainerCallback")
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(**dict.fromkeys(names, object)))
    monkeypatch.setitem(sys.modules, "pair_metrics", types.SimpleNamespace(HealthMetricsTracker=object))
    return tcfg, load_training_module("common")


def _pins_before_the_added_arms(tcfg, monkeypatch):
    """Pin only the methods published before the added arms, so that they are new methods for the host."""
    added = ("confirmed_dpo", "confirmedflipped_dpo")
    pins = {method: revision for method, revision in tcfg.DPO_MODEL_REVISIONS.items() if method not in added}
    monkeypatch.setattr(tcfg, "DPO_MODEL_REVISIONS", pins)


def test_a_new_host_with_the_token_may_train_and_upload_only_new_methods(tmp_path, monkeypatch):
    tcfg, common = _real_common(tmp_path, monkeypatch, ["qwen3-1.7b"], token=True)
    _pins_before_the_added_arms(tcfg, monkeypatch)
    with pytest.raises(SystemExit, match="dpo: qwen3-1.7b's methods were published from another host; name new ones"):
        common.check_methods("dpo", [])
    with pytest.raises(SystemExit, match=r"\['audit_dpo'\] are published; this host trains and uploads new methods"):
        common.check_methods("dpo", ["confirmedflipped_dpo", "audit_dpo"])
    common.check_methods("dpo", ["confirmed_dpo", "confirmedflipped_dpo"])
    done = common.run_dir("full_dpo", 42) / "done.json"
    done.parent.mkdir(parents=True)
    done.write_text("{}", encoding="utf-8")
    common.check_methods("dpo", [])  # the host that trained the published runs
    common.check_methods("dpo", ["audit_dpo"])


def test_without_the_token_or_published_runs_nothing_is_stopped(tmp_path, monkeypatch):
    tcfg, common = _real_common(tmp_path, monkeypatch, ["qwen3-1.7b"], token=False)
    common.check_methods("dpo", [])  # nothing can be uploaded: a reproduction from scratch
    common.check_methods("dpo", ["audit_dpo"])
    (tmp_path / "hf").write_text("not a token\n", encoding="utf-8")
    monkeypatch.setattr(tcfg, "DPO_MODEL_REVISIONS", {})  # nothing published yet
    common.check_methods("dpo", [])


def test_each_model_gets_its_own_methods_from_dataset_json(tmp_path, monkeypatch):
    _, common = _real_common(tmp_path, monkeypatch, ["qwen3-1.7b"], token=False)
    assert common.model_methods(common.load_dataset_pointer()) == [*SIX, "confirmed_dpo", "confirmedflipped_dpo"]
    _, common = _real_common(tmp_path, monkeypatch, ["qwen3-0.6b"], token=False)
    assert common.model_methods(common.load_dataset_pointer()) == SIX


def test_run_all_runs_the_arm_stages_with_the_named_arms_and_every_stage_without(monkeypatch):
    ran = []
    added = ["confirmed_dpo", "confirmedflipped_dpo"]
    tcfg, run_all = _load("run_all", monkeypatch, ["qwen3-1.7b", *added], {"common": _common()})
    monkeypatch.setattr(run_all.subprocess, "run", lambda args, check: ran.append([Path(args[2]).name, *args[3:]]))
    run_all.main()
    stages = ("ref_cache", "dpo", "generate", "publish_dpo")  # the replies are uploaded before the host stops
    assert ran == [[f"{stage}.py", "qwen3-1.7b", *added] for stage in stages]
    assert all((config.GPU / f"{stage}.py").is_file() for stage in tcfg.ARM_STAGES)
    ran.clear()
    monkeypatch.setattr(sys, "argv", ["run_all.py", "qwen3-1.7b"])
    run_all.main()
    assert ran == [[f"{stage}.py", "qwen3-1.7b"] for stage in tcfg.STAGES]


def test_the_arena_hard_configuration_runs_only_generate_py_and_passes_it_its_own_name(monkeypatch, caplog):
    ran = []
    five = ["full_dpo", "selective_dpo", "audit_dpo", "confirmed_dpo", "confirmedflipped_dpo"]
    _, run_all = _load("run_all", monkeypatch, ["qwen3-1.7b-arena-hard", *five], {"common": _common()})
    monkeypatch.setattr(run_all.subprocess, "run", lambda args, check: ran.append([Path(args[2]).name, *args[3:]]))
    caplog.set_level(logging.INFO, logger=run_all.logger.name)
    run_all.main()
    assert ran == [["generate.py", "qwen3-1.7b-arena-hard", *five]]  # its slug, qwen3-1.7b, would load the base one
    assert "run_all: qwen3-1.7b-arena-hard full_dpo" in caplog.text
    ran.clear()
    monkeypatch.setattr(sys, "argv", ["run_all.py", "qwen3-1.7b-arena-hard"])
    run_all.main()
    assert ran == [["generate.py", "qwen3-1.7b-arena-hard"]]


def _load_dpo(monkeypatch, argv, common, tcfg=None):
    """Load dpo.py with stand-ins for its modules and a dataset loader that names the set and revision."""
    loaded = lambda repo, method, revision: {"train": f"{method}@{revision}", "validation": "val"}  # noqa: E731
    stubs = {
        "common": common,
        "pair_dpo": types.SimpleNamespace(PairLoggingDPOTrainer=object),
        "datasets": types.SimpleNamespace(Dataset=object, load_dataset=loaded),
    }
    stubs |= {name: types.SimpleNamespace() for name in ("pair_metrics", "publish_dpo", "torch", "checkpoint_store")}
    return _load("dpo", monkeypatch, argv, stubs, tcfg)[1]


def test_dpo_trains_only_the_named_methods_and_stops_on_an_unknown_one(monkeypatch):
    checked = []
    common = _common(check_methods=lambda script, named: checked.append((script, named)))
    dpo = _load_dpo(monkeypatch, ["qwen3-1.7b", "confirmedflipped_dpo", "confirmed_dpo"], common)
    trained = []
    monkeypatch.setattr(dpo, "run_dpo_arm", lambda method, seed, train, val, **kwargs: trained.append((method, train)))
    dpo.main()
    assert trained == [("confirmedflipped_dpo", "confirmedflipped_dpo@r1"), ("confirmed_dpo", "confirmed_dpo@r1")]
    monkeypatch.setattr(sys, "argv", ["dpo.py", "qwen3-1.7b"])
    dpo.main()
    assert [m for m, _ in trained[2:]] == [*SIX, "confirmed_dpo", "confirmedflipped_dpo"]
    assert checked == [("dpo", ["confirmedflipped_dpo", "confirmed_dpo"]), ("dpo", [])]
    monkeypatch.setattr(sys, "argv", ["dpo.py", "qwen3-1.7b", "audit_drop"])
    with pytest.raises(SystemExit, match="unknown methods"):
        dpo.main()


def test_the_added_arms_are_qwen3_1_7b_methods_only(monkeypatch):
    dpo = _load_dpo(monkeypatch, ["qwen3-0.6b", "confirmed_dpo", "confirmedflipped_dpo"], _common())
    with pytest.raises(SystemExit, match=r"unknown methods \['confirmed_dpo', 'confirmedflipped_dpo'\]"):
        dpo.main()
    trained = []
    monkeypatch.setattr(dpo, "run_dpo_arm", lambda method, seed, train, val, **kwargs: trained.append(method))
    monkeypatch.setattr(sys, "argv", ["dpo.py", "qwen3-0.6b"])
    dpo.main()
    assert trained == SIX


def test_a_new_host_stops_before_retraining_or_republishing_a_published_method(tmp_path, monkeypatch):
    tcfg, common = _real_common(tmp_path, monkeypatch, ["qwen3-1.7b"], token=True)
    _pins_before_the_added_arms(tcfg, monkeypatch)
    dpo = _load_dpo(monkeypatch, ["qwen3-1.7b", "audit_dpo"], common, tcfg)
    trained = []
    monkeypatch.setattr(dpo, "run_dpo_arm", lambda method, seed, train, val, **kwargs: trained.append(method))
    with pytest.raises(SystemExit, match=r"dpo: \['audit_dpo'\] are published"):
        dpo.main()
    monkeypatch.setattr(sys, "argv", ["dpo.py", "qwen3-1.7b", "confirmedflipped_dpo"])
    dpo.main()
    assert trained == ["confirmedflipped_dpo"]
    stubs = {"common": common, "huggingface_hub": types.SimpleNamespace(HfApi=object)}
    _, publish_dpo = _load("publish_dpo", monkeypatch, ["qwen3-1.7b"], stubs, tcfg)
    with pytest.raises(SystemExit, match="publish_dpo: qwen3-1.7b's methods were published from another host"):
        publish_dpo.main()


def test_publishing_named_methods_uploads_only_those_and_leaves_the_sft_repo_s_index(tmp_path, monkeypatch):
    common = _common(run_dir=lambda method, seed: tmp_path / method, is_done=lambda folder: True)
    stubs = {"common": common, "huggingface_hub": types.SimpleNamespace(HfApi=object)}
    added = ["confirmed_dpo", "confirmedflipped_dpo"]
    tcfg, publish_dpo = _load("publish_dpo", monkeypatch, ["qwen3-1.7b", *added], stubs)
    monkeypatch.setattr(tcfg, "HF_TOKEN_FILE", __file__)
    published, extras = [], []
    monkeypatch.setattr(publish_dpo, "publish_arm", lambda method, seed, folder: published.append(method))
    monkeypatch.setattr(publish_dpo, "publish_sft_extras", lambda seed: extras.append(seed))
    publish_dpo.main()
    assert (published, extras) == (added, [])
    monkeypatch.setattr(sys, "argv", ["publish_dpo.py", "qwen3-1.7b"])
    publish_dpo.main()
    assert published[2:] == [*SIX, *added] and extras == [42]


def test_replies_generated_before_a_failed_upload_name_the_weights_uploaded_later(tmp_path, monkeypatch):
    write = lambda path, payload: path.write_text(json.dumps(payload), encoding="utf-8")  # noqa: E731
    stubs = {"common": _common(write_json=write), "huggingface_hub": types.SimpleNamespace(HfApi=object)}
    _, publish_dpo = _load("publish_dpo", monkeypatch, ["qwen3-1.7b"], stubs)
    (tmp_path / "model").mkdir()
    write(tmp_path / "gen_summary.json", {"arm": "confirmedflipped_dpo", "model": "/root/out/model", "revision": None})
    commits = []

    def upload_folder(**kwargs):
        commits.append(kwargs["folder_path"])
        return types.SimpleNamespace(oid=f"c{len(commits)}")

    hub = types.SimpleNamespace(upload_folder=upload_folder)
    repo = "auditdpo/qwen3-1.7b-confirmed-flipped-dpo"
    assert (
        publish_dpo._upload_arm_files(hub, tmp_path, repo, "confirmedflipped_dpo", weights_done=False, has_gens=True)
        == "c2"
    )
    summary = json.loads((tmp_path / "gen_summary.json").read_text(encoding="utf-8"))
    assert summary == {"arm": "confirmedflipped_dpo", "model": repo, "revision": "c1"}  # the weights' commit
    publish_dpo._name_checkpoint(tmp_path / "gen_summary.json", "other", "c9")  # a named checkpoint is kept
    assert json.loads((tmp_path / "gen_summary.json").read_text(encoding="utf-8"))["revision"] == "c1"


def test_a_run_s_manifest_names_where_its_reference_log_probs_came_from(tmp_path, monkeypatch):
    dpo = _load_dpo(monkeypatch, ["qwen3-1.7b"], _common())
    assert dpo.ref_cache_source(tmp_path) == "this host's full_dpo run"
    (tmp_path / "source.json").write_text('{"repo": "auditdpo/qwen3-1.7b-full-dpo", "revision": "3c9"}', "utf-8")
    assert dpo.ref_cache_source(tmp_path) == "auditdpo/qwen3-1.7b-full-dpo@3c9"


def test_an_arm_without_full_dpo_s_reference_log_probs_stops_before_loading_a_model(tmp_path, monkeypatch):
    common = _common(
        run_dir=lambda method, seed, out_dir=None: tmp_path / method,
        trained=lambda folder: False,
        set_deterministic=lambda seed: None,
        sft_model_source=lambda seed, out_dir=None: ("auditdpo/qwen3-1.7b-sft", "416"),
    )
    dpo = _load_dpo(monkeypatch, ["qwen3-1.7b"], common)
    monkeypatch.setattr(
        dpo, "pair_dpo", types.SimpleNamespace(REF_CACHE="ref", lookup_cached_ref_logps=lambda p, d: None)
    )
    with pytest.raises(SystemExit, match="no reference log-probs for confirmedflipped_dpo .* run ref_cache.py first"):
        dpo.run_dpo_arm("confirmedflipped_dpo", 42, [], [], dataset_repo="auditdpo/train", dataset_revision="r1")


def _load_ref_cache(tmp_path, monkeypatch, argv, covered, *, gpu="NVIDIA H100 PCIe", sft=SFT, ran_full=False):
    """Load ref_cache.py with stand-ins that record what it fetches, saves and checks, and cover ``covered``."""
    seen = {"saved": [], "fetched": [], "checked": []}

    def save(path, raw, pairs):  # as pair_dpo's: a file already there is kept
        if path.exists():
            return
        seen["saved"].append((path.name, raw, list(pairs.prompt_id)))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("cache", encoding="utf-8")

    def download(repo, filename, revision):
        seen["fetched"].append((repo, filename, revision))
        path = tmp_path / filename.replace("/", "_")
        if filename.endswith(".json"):
            path.write_text(json.dumps({"sft_source": sft[0], "sft_revision": sft[1]}), encoding="utf-8")
        else:
            pd.DataFrame({"prompt_id": [filename]}).to_parquet(path)
        return str(path)

    common = _common(
        run_dir=lambda method, seed: tmp_path / method / f"seed{seed}",
        is_done=lambda folder: ran_full and folder.parent.name == "full_dpo",
        write_json=lambda path, payload: path.write_text(json.dumps(payload), encoding="utf-8"),
        sft_model_source=lambda seed: SFT,
        check_methods=lambda script, named: seen["checked"].append((script, named)),
    )
    pair_dpo = types.SimpleNamespace(
        REF_CACHE="ref_logps_fp32",
        save_ref_logps_cache=save,
        lookup_cached_ref_logps=lambda path, raw: ([0.0], [0.0]) if raw.split("/")[0] in covered else None,
    )
    loaded = lambda repo, method, revision: {s: f"{method}/{s}@{revision}" for s in ("train", "validation")}  # noqa: E731
    stubs = {
        "common": common,
        "pair_dpo": pair_dpo,
        "torch": types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: gpu)
        ),
        "datasets": types.SimpleNamespace(DatasetDict=dict, load_dataset=loaded),
        "huggingface_hub": types.SimpleNamespace(hf_hub_download=download, HfApi=object),
    }
    _, publish_dpo = _load("publish_dpo", monkeypatch, argv, stubs)
    monkeypatch.setitem(sys.modules, "publish_dpo", publish_dpo)
    tcfg, ref_cache = _load("ref_cache", monkeypatch, argv, stubs)
    return tcfg, ref_cache, seen


def test_ref_cache_seeds_full_dpo_s_published_reference_once_and_stops_on_a_method_it_does_not_cover(
    tmp_path, monkeypatch
):
    argv = ["qwen3-1.7b", "confirmed_dpo", "confirmedflipped_dpo"]
    tcfg, ref_cache, seen = _load_ref_cache(
        tmp_path, monkeypatch, argv, covered={"confirmed_dpo", "confirmedflipped_dpo"}
    )
    ref_cache.main()
    revision = tcfg.MODELS["qwen3-1.7b"].dpo_model_revisions["full_dpo"]
    files = ("run/manifest.json", "run/pair_losses_train.parquet", "run/pair_losses_val.parquet")
    assert seen["fetched"] == [("auditdpo/qwen3-1.7b-full-dpo", name, revision) for name in files]
    assert seen["saved"] == [
        ("train.parquet", "full_dpo/train@r1", ["run/pair_losses_train.parquet"]),
        ("val.parquet", "full_dpo/validation@r1", ["run/pair_losses_val.parquet"]),
    ]
    source = json.loads((tmp_path / "ref_logps_fp32" / "seed42" / "source.json").read_text(encoding="utf-8"))
    assert source == {
        "repo": "auditdpo/qwen3-1.7b-full-dpo",
        "revision": revision,
        "sft_source": SFT[0],
        "sft_revision": SFT[1],
    }
    assert seen["checked"] == [("ref_cache", ["confirmed_dpo", "confirmedflipped_dpo"])]
    _, ref_cache, seen = _load_ref_cache(tmp_path, monkeypatch, argv, covered={"confirmed_dpo"})
    with pytest.raises(SystemExit, match="lacks confirmedflipped_dpo's train pairs; not training"):
        ref_cache.main()
    assert seen["saved"] == seen["fetched"] == []  # a complete cache is kept, not downloaded again


def test_a_stopped_seeding_is_redone_and_a_host_that_ran_full_dpo_keeps_its_own_cache(tmp_path, monkeypatch):
    argv = ["qwen3-1.7b", "confirmedflipped_dpo"]
    folder = tmp_path / "ref_logps_fp32" / "seed42"
    folder.mkdir(parents=True)
    (folder / "train.parquet").write_text("from a stopped attempt", encoding="utf-8")
    _, ref_cache, seen = _load_ref_cache(tmp_path, monkeypatch, argv, covered={"confirmedflipped_dpo"})
    ref_cache.main()
    assert [name for name, *_ in seen["saved"]] == ["train.parquet", "val.parquet"]
    assert (folder / "train.parquet").read_text(encoding="utf-8") == "cache"
    (folder / "source.json").unlink()
    _, ref_cache, seen = _load_ref_cache(tmp_path, monkeypatch, argv, covered={"confirmedflipped_dpo"}, ran_full=True)
    ref_cache.main()
    assert seen["saved"] == seen["fetched"] == []


def test_with_no_published_full_dpo_run_the_cache_is_computed_once_from_the_sft_model_as_full_dpo_would(
    tmp_path, monkeypatch
):
    seen, saved, models = [], [], iter(["policy", "reference"])
    local = (str(tmp_path / "sft" / "seed42" / "model"), None)

    class Trainer:
        def get_train_dataloader(self):
            seen.append("train reference log-probs")

        def get_eval_dataloader(self):
            seen.append("eval reference log-probs")

        def reference_table(self, split):
            return pd.DataFrame({"prompt_id": [split]})

    def build(model, reference, tokenizer, train, val, args, callbacks):
        seen.append((model, reference, tokenizer, train, val, args, callbacks))
        return Trainer()

    def write(path, payload):  # as common's: its folder made first
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    common = _common(
        run_dir=lambda method, seed: tmp_path / method / f"seed{seed}",
        is_done=lambda folder: False,
        write_json=write,
        sft_model_source=lambda seed: local,
        set_deterministic=lambda seed: seen.append(f"seed {seed}"),
        load_tokenizer=lambda source, revision: "tokenizer",
        load_model=lambda source, revision, fp32_weights: fp32_weights and next(models),
    )
    pair_dpo = types.SimpleNamespace(
        REF_CACHE="ref_logps_fp32",
        build_dpo_config=lambda output_dir, seed: (Path(output_dir).name, seed),
        build_dpo_trainer=build,
        save_ref_logps_cache=lambda path, raw, pairs: saved.append((path.name, raw, list(pairs.prompt_id))),
        lookup_cached_ref_logps=lambda path, raw: ([0.0], [0.0]),
    )
    loaded = lambda repo, method, revision: {s: f"{method}/{s}@{revision}" for s in ("train", "validation")}  # noqa: E731
    stubs = {
        "common": common,
        "pair_dpo": pair_dpo,
        "torch": types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, get_device_name=str)),
        "datasets": types.SimpleNamespace(DatasetDict=dict, load_dataset=loaded),
        "huggingface_hub": types.SimpleNamespace(hf_hub_download=None, HfApi=object),
    }
    monkeypatch.setattr(sys, "argv", ["ref_cache.py", "qwen3-8b"])
    tcfg = load_training_module("config")
    monkeypatch.setattr(tcfg, "DPO_MODEL_REVISIONS", {})  # no Full DPO run of its own published yet
    _, publish_dpo = _load("publish_dpo", monkeypatch, ["qwen3-8b"], stubs, tcfg)
    monkeypatch.setitem(sys.modules, "publish_dpo", publish_dpo)
    _, ref_cache = _load("ref_cache", monkeypatch, ["qwen3-8b"], stubs, tcfg)
    published = tmp_path / "sft" / "seed42" / "published.json"
    published.parent.mkdir(parents=True)
    published.write_text(json.dumps({"repo": "auditdpo/qwen3-8b-sft", "revision": "c" * 40}), encoding="utf-8")
    ref_cache.main()  # on any GPU: the host's is not checked
    train, val = "full_dpo/train@r1", "full_dpo/validation@r1"
    assert seen == [
        "seed 42",
        ("policy", "reference", "tokenizer", train, val, ("trainer_tmp", 42), []),
        "train reference log-probs",
        "eval reference log-probs",
    ]
    assert saved == [("train.parquet", train, ["train"]), ("val.parquet", val, ["eval"])]
    source = json.loads((tmp_path / "ref_logps_fp32" / "seed42" / "source.json").read_text(encoding="utf-8"))
    assert source == {
        "repo": "auditdpo/qwen3-8b-sft",
        "revision": "c" * 40,
        "sft_source": local[0],
        "sft_revision": None,
    }
    seen.clear()
    ref_cache.main()
    assert seen == []  # a complete cache is kept


def test_run_all_skips_the_sft_run_and_its_upload_once_an_sft_checkpoint_is_pinned(monkeypatch):
    ran = []
    tcfg, run_all = _load("run_all", monkeypatch, ["qwen3-8b"], {"common": _common()})
    monkeypatch.setattr(run_all.subprocess, "run", lambda args, check: ran.append(Path(args[2]).stem))
    monkeypatch.setattr(tcfg, "SFT_MODEL_REPO", "")
    run_all.main()
    assert ran == ["sft", "publish_sft", "ref_cache", "dpo"]
    ran.clear()
    monkeypatch.setattr(tcfg, "SFT_MODEL_REPO", "auditdpo/qwen3-8b-sft")
    run_all.main()
    assert ran == ["ref_cache", "dpo"]


def test_ref_cache_stops_on_another_gpu_type_or_a_reference_from_another_sft_checkpoint(tmp_path, monkeypatch):
    argv = ["qwen3-1.7b", "confirmedflipped_dpo"]
    _, ref_cache, seen = _load_ref_cache(tmp_path, monkeypatch, argv, {"confirmedflipped_dpo"}, gpu="NVIDIA H100 NVL")
    with pytest.raises(
        SystemExit, match="this host has NVIDIA H100 NVL; qwen3-1.7b's DPO runs trained on NVIDIA H100 PCIe"
    ):
        ref_cache.main()
    assert seen["fetched"] == []
    other = (SFT[0], "0" * 40)
    _, ref_cache, seen = _load_ref_cache(tmp_path, monkeypatch, argv, {"confirmedflipped_dpo"}, sft=other)
    with pytest.raises(SystemExit, match=r"trained from \(.*'0{40}'\), not \(.*'416063e"):
        ref_cache.main()
    assert seen["saved"] == []


def test_the_new_arms_are_in_the_bundle_and_their_cards_say_what_llama_decided(monkeypatch):
    assert "ref_cache.py" in bundle.training_files()
    monkeypatch.setattr(sys, "argv", ["publish_dpo.py", "qwen3-1.7b"])
    tcfg = load_training_module("config")
    monkeypatch.setitem(sys.modules, "config", tcfg)
    monkeypatch.setitem(sys.modules, "common", types.SimpleNamespace())
    publish_dpo = load_training_module("publish_dpo")
    assert publish_dpo.repo_id_for_arm("confirmed_dpo") == "auditdpo/qwen3-1.7b-confirmed-dpo"
    assert publish_dpo.repo_id_for_arm("confirmedflipped_dpo") == "auditdpo/qwen3-1.7b-confirmed-flipped-dpo"
    said = {
        "audit_dpo": "have their labels swapped where the pair is difficult and three judges",
        "confirmed_dpo": "all preferred the chosen answer ([Llama 3.3 licence]",
        "confirmedflipped_dpo": "with the labels swapped where it was the rejected one ([Llama 3.3 licence]",
        "selective_dpo": None,
    }
    for method, text in said.items():
        card = publish_dpo.arm_model_card({"sft_source": "auditdpo/qwen3-1.7b-sft", "method": method}, {}, "repo")
        assert ("Built with Llama" in card) is (text is not None) and (text is None or text in card)
        assert ("A difficult pair is one of the half that Selective DPO's released" in card) is (text is not None)
