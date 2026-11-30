"""Unit tests for the GPU bundle's generate.py: stripping, model sources and arm selection (no torch or network)."""

import sys
import types

import pytest
from training_loader import load_training_module


def _load_generate(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["generate.py", "qwen3-0.6b"])
    tcfg = load_training_module("config")
    monkeypatch.setitem(sys.modules, "config", tcfg)
    monkeypatch.setitem(sys.modules, "benchmarks", load_training_module("benchmarks"))
    common = types.SimpleNamespace(run_dir=lambda arm, seed, out_dir=None: tmp_path / arm / f"seed{seed}")
    monkeypatch.setitem(sys.modules, "common", common)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(inference_mode=lambda: lambda f: f))
    transformers = types.SimpleNamespace(PreTrainedModel=object, PreTrainedTokenizerBase=object)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "publish_dpo", load_training_module("publish_dpo"))
    return tcfg, load_training_module("generate")


def test_generate_strips_each_reply_and_gives_turn_two_the_stripped_turn_one(tmp_path, monkeypatch):
    _, gen = _load_generate(tmp_path, monkeypatch)
    tokenizer = types.SimpleNamespace(all_special_ids=[9], decode=lambda ids, skip_special_tokens: f"\n r{len(ids)} \n")
    seen = []

    def fake_batch(model: object, tok: object, convs: list[list[dict[str, str]]]) -> list[dict[str, object]]:
        seen.extend(convs)
        return gen.decode_replies(tok, [[5, 6, 9, 9]] * len(convs), [3] * len(convs), [9])

    monkeypatch.setattr(gen, "generate_batch", fake_batch)
    items = [{"benchmark": "mt_bench", "prompt_id": "mt_81", "category": "writing", "turns": ["Write.", "Rewrite."]}]
    [row] = gen.generate_for_items(None, tokenizer, items)
    assert row["responses"] == ["r2", "r2"] and row["response_chars"] == [2, 2]
    assert row["response_tokens"] == [2, 2] and row["finish_reasons"] == ["stop", "stop"]
    assert seen[1] == [
        {"role": "user", "content": "Write."},
        {"role": "assistant", "content": "r2"},
        {"role": "user", "content": "Rewrite."},
    ]


def test_generate_stops_on_a_dpo_arm_without_weights_but_not_on_sft_or_a_finished_arm(tmp_path, monkeypatch):
    tcfg, gen = _load_generate(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="no trained model for audit_dpo seed42"):
        gen.run_for_arm("audit_dpo", 42, [])
    assert gen._model_source("sft", 42) == (tcfg.SFT_MODEL_REPO, tcfg.SFT_MODEL_REVISION)
    (tmp_path / "full_dpo" / "seed42").mkdir(parents=True)
    (tmp_path / "full_dpo" / "seed42" / "generations_done.json").write_text("{}", encoding="utf-8")
    assert gen.run_for_arm("full_dpo", 42, []) is None


def test_generate_downloads_a_pinned_published_arm_with_the_token(tmp_path, monkeypatch):
    tcfg, gen = _load_generate(tmp_path, monkeypatch)
    sha = "a" * 40
    monkeypatch.setattr(tcfg, "DPO_MODEL_REVISIONS", {"full_dpo": sha})
    assert gen._model_source("full_dpo", 42) == ("auditdpo/qwen3-0.6b-full_dpo-seed42", sha)
    with pytest.raises(SystemExit, match="none pinned"):
        gen._model_source("audit_dpo", 42)
    token = tmp_path / "hf"
    token.write_text("secret\n", encoding="utf-8")
    monkeypatch.setattr(tcfg, "HF_TOKEN_FILE", str(token))
    calls = []

    def download(name: str, revision: str, token: str | None) -> str:
        calls.append((name, revision, token))
        return "/cache/full_dpo"

    monkeypatch.setattr(gen, "snapshot_download", download)
    assert gen._weights("auditdpo/qwen3-0.6b-full_dpo-seed42", sha) == "/cache/full_dpo"
    assert calls == [("auditdpo/qwen3-0.6b-full_dpo-seed42", sha, "secret")]
    assert gen._weights("/root/out/model", None) == "/root/out/model"  # a local run is used as it is


def test_generate_runs_only_the_named_arms_and_stops_on_an_unknown_one(tmp_path, monkeypatch):
    _, gen = _load_generate(tmp_path, monkeypatch)
    monkeypatch.setattr(
        gen.common, "load_dataset_pointer", lambda: {"methods": ["full_dpo", "audit_dpo"]}, raising=False
    )
    monkeypatch.setattr(gen.benchmarks, "load_benchmark_prompts", lambda: [])
    ran = []
    monkeypatch.setattr(gen, "run_for_arm", lambda arm, seed, items: ran.append(arm))
    monkeypatch.setattr(sys, "argv", ["generate.py", "qwen3-0.6b", "audit_dpo"])
    gen.main()
    assert ran == ["audit_dpo"]
    monkeypatch.setattr(sys, "argv", ["generate.py", "qwen3-0.6b"])
    gen.main()
    assert ran == ["audit_dpo", "sft", "full_dpo", "audit_dpo"]
    monkeypatch.setattr(sys, "argv", ["generate.py", "qwen3-0.6b", "ful_dpo"])
    with pytest.raises(SystemExit, match="unknown arms"):
        gen.main()
