"""Unit tests for the GPU bundle's generate.py: stripping, model sources and arm selection (no torch or network)."""

import json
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

    def fake_batch(
        model: object, tok: object, convs: list[list[dict[str, str]]], *decoding: object
    ) -> list[dict[str, object]]:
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
    monkeypatch.setattr(tcfg, "DPO_MODEL_REVISIONS", {})  # no published model pinned either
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
    assert gen._model_source("full_dpo", 42) == ("auditdpo/qwen3-0.6b-full-dpo", sha)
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
    assert gen._weights("auditdpo/qwen3-0.6b-full-dpo", sha) == "/cache/full_dpo"
    assert calls == [("auditdpo/qwen3-0.6b-full-dpo", sha, "secret")]
    assert gen._weights("/root/out/model", None) == "/root/out/model"  # a local run is used as it is


def test_generate_runs_only_the_named_arms_and_stops_on_an_unknown_one(tmp_path, monkeypatch):
    _, gen = _load_generate(tmp_path, monkeypatch)
    pointer = {"methods": {"qwen3-0.6b": ["full_dpo", "audit_dpo"], "qwen3-1.7b": ["confirmed_dpo"]}}
    monkeypatch.setattr(gen.common, "load_dataset_pointer", lambda: pointer, raising=False)
    monkeypatch.setattr(gen.common, "model_methods", lambda p: p["methods"]["qwen3-0.6b"], raising=False)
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


def test_a_local_run_s_replies_name_its_published_checkpoint_once_uploaded(tmp_path, monkeypatch):
    _, gen = _load_generate(tmp_path, monkeypatch)
    assert gen._recorded_source(tmp_path, "/root/out/model", None) == ("/root/out/model", None)  # not uploaded
    record = {"repo": "auditdpo/qwen3-1.7b-confirmed-flipped-dpo", "revision": "b" * 40}
    (tmp_path / "published.json").write_text(json.dumps(record), encoding="utf-8")
    assert gen._recorded_source(tmp_path, "/root/out/model", None) == (record["repo"], record["revision"])
    assert gen._recorded_source(tmp_path, "auditdpo/x", "c" * 40) == ("auditdpo/x", "c" * 40)  # a pinned download


def test_each_benchmark_decodes_as_selective_dpo_and_fastchat_do(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["generate.py", "qwen3-1.7b"])
    tcfg = load_training_module("config")
    assert tcfg.GEN_TEMPERATURE == {"alpaca_eval": 0.7, "arena_hard": 0.0}
    assert tcfg.GEN_MAX_NEW_TOKENS == {"alpaca_eval": 2048, "arena_hard": 4096, "mt_bench": 1024}
    assert set(tcfg.MT_BENCH_TEMPERATURES) == {
        "writing",
        "roleplay",
        "extraction",
        "math",
        "coding",
        "reasoning",
        "stem",
        "humanities",
    }
    assert (tcfg.GEN_TOP_P, tcfg.GEN_TOP_K) == (1.0, 50)


def test_a_batch_holds_one_decoding_setting(tmp_path, monkeypatch):
    tcfg, gen = _load_generate(tmp_path, monkeypatch)
    monkeypatch.setattr(tcfg, "GEN_BATCH_SIZE", 2)
    items = [
        {"benchmark": "alpaca_eval", "prompt_id": "a0", "category": "c", "turns": ["Q"]},
        {"benchmark": "arena_hard", "prompt_id": "h0", "category": "c", "turns": ["Q"]},
        {"benchmark": "mt_bench", "prompt_id": "m81", "category": "writing", "turns": ["P", "F"]},
        {"benchmark": "mt_bench", "prompt_id": "m111", "category": "math", "turns": ["P", "F"]},
        {"benchmark": "mt_bench", "prompt_id": "m82", "category": "writing", "turns": ["P", "F"]},
    ]
    assert [gen.setting(item) for item in items] == [(0.7, 2048), (0.0, 4096), (0.7, 1024), (0.0, 1024), (0.7, 1024)]
    assert gen.batches(items) == [(0, [0]), (0, [1]), (0, [2, 4]), (0, [3]), (1, [2, 4]), (1, [3])]


def test_generate_saves_each_batch_and_a_stopped_run_resumes_without_redoing_them(tmp_path, monkeypatch):
    tcfg, gen = _load_generate(tmp_path, monkeypatch)
    monkeypatch.setattr(tcfg, "GEN_BATCH_SIZE", 2)
    items = [{"benchmark": "alpaca_eval", "prompt_id": f"a{i}", "category": "c", "turns": [f"Q{i}"]} for i in range(3)]
    items += [
        {"benchmark": "mt_bench", "prompt_id": f"m{i}", "category": "writing", "turns": [f"P{i}", f"F{i}"]}
        for i in range(2)
    ]
    assert gen.batches(items) == [(0, [0, 1]), (0, [2]), (0, [3, 4]), (1, [3, 4])]  # turn 1 of all, then turn 2
    calls, stop_at = [], {"n": 3}

    def fake_batch(
        model: object, tok: object, convs: list[list[dict[str, str]]], setting: tuple[float, int], seed: int
    ) -> list[dict[str, object]]:
        calls.append(([c[-1]["content"] for c in convs], setting, seed))
        if len(calls) == stop_at["n"]:
            raise RuntimeError("the instance went down")
        reply = {"tokens": 1, "finish": "stop", "prompt_tokens": 1, "special_tokens": 0}
        return [reply | {"text": f"r({' / '.join(m['content'] for m in c)})"} for c in convs]

    monkeypatch.setattr(gen, "generate_batch", fake_batch)
    progress = tmp_path / "replies.partial.jsonl"
    with pytest.raises(RuntimeError):
        gen.generate_for_items(None, None, items, progress, 42)
    assert len(progress.read_text(encoding="utf-8").splitlines()) == 3  # the two finished batches
    progress.write_text(progress.read_text(encoding="utf-8") + '{"benchmark": "torn', encoding="utf-8")
    calls.clear()
    stop_at["n"] = 0
    resumed = gen.generate_for_items(None, None, items, progress, 42)
    # only the batches the stopped run had not saved, at their settings and the seeds an unbroken run gives them
    assert calls == [(["P0", "P1"], (0.7, 1024), 42002), (["F0", "F1"], (0.7, 1024), 42003)]
    calls.clear()
    whole = gen.generate_for_items(None, None, items, None, 42)
    assert resumed == whole and [seed for _, _, seed in calls] == [42000, 42001, 42002, 42003]
    lines = progress.read_text(encoding="utf-8").splitlines()
    assert lines[3] == '{"benchmark": "torn' and all(json.loads(line) for line in lines[4:])  # appended on new lines
    assert calls[0][1] == (0.7, 2048)
    assert resumed[4]["responses"] == ["r(P1)", "r(P1 / r(P1) / F1)"]  # turn 2 sees the saved turn-1 reply


def test_a_benchmark_left_out_is_skipped_and_the_others_keep_their_batch_numbers(tmp_path, monkeypatch):
    tcfg, gen = _load_generate(tmp_path, monkeypatch)
    monkeypatch.setattr(tcfg, "GEN_BATCH_SIZE", 2)
    items = [
        {"benchmark": "alpaca_eval", "prompt_id": "a0", "category": "c", "turns": ["Q"]},
        {"benchmark": "arena_hard", "prompt_id": "h0", "category": "c", "turns": ["H"]},
        {"benchmark": "mt_bench", "prompt_id": "m0", "category": "writing", "turns": ["P", "F"]},
    ]
    seeds = {}

    def fake_batch(model: object, tok: object, convs: list, setting: tuple, seed: int) -> list[dict[str, object]]:
        seeds[convs[0][-1]["content"]] = seed
        return [{"text": "r", "tokens": 1, "finish": "stop", "prompt_tokens": 1, "special_tokens": 0}] * len(convs)

    monkeypatch.setattr(gen, "generate_batch", fake_batch)
    monkeypatch.setattr(tcfg, "GEN_BENCHMARKS", ("alpaca_eval", "mt_bench"))
    rows = gen.generate_for_items(None, None, items, None, 42)
    assert [r["prompt_id"] for r in rows] == ["a0", "m0"] and "H" not in seeds
    without = dict(seeds)
    monkeypatch.setattr(tcfg, "GEN_BENCHMARKS", ("alpaca_eval", "arena_hard", "mt_bench"))
    gen.generate_for_items(None, None, items, None, 42)
    assert {k: seeds[k] for k in without} == without  # adding Arena-Hard back leaves every other batch's seed
