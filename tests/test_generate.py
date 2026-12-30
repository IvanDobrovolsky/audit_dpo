"""Unit tests for the GPU bundle's generate.py: stripping, model sources and arm selection (no torch or network)."""

import contextlib
import json
import sys
import types

import pytest
from training_loader import load_training_module

REPLIES = {"repo": "auditdpo/eval", "revision": "e" * 40}  # dataset.json's published replies
ODD = "a\u2028b\u2029c\x85d"  # json.dumps leaves these raw, and str.splitlines splits on them


def _load_generate(tmp_path, monkeypatch, model="qwen3-0.6b", **common_stubs):
    monkeypatch.setattr(sys, "argv", ["generate.py", model])
    tcfg = load_training_module("config")
    monkeypatch.setitem(sys.modules, "config", tcfg)
    monkeypatch.setitem(sys.modules, "benchmarks", load_training_module("benchmarks"))
    run_dir = lambda arm, seed, out_dir=None: tmp_path / arm / f"seed{seed}"  # noqa: E731
    monkeypatch.setitem(sys.modules, "common", types.SimpleNamespace(run_dir=run_dir, **common_stubs))
    cuda = types.SimpleNamespace(is_available=lambda: False)
    autocast = lambda *args, **kwargs: contextlib.nullcontext()  # noqa: E731
    torch = types.SimpleNamespace(inference_mode=lambda: lambda f: f, cuda=cuda, autocast=autocast, bfloat16=None)
    monkeypatch.setitem(sys.modules, "torch", torch)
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


def test_a_saved_reply_holding_a_line_separator_is_kept_on_resume(tmp_path, monkeypatch):
    _, gen = _load_generate(tmp_path, monkeypatch)
    progress = tmp_path / "replies.partial.jsonl"
    line = {"benchmark": "arena_hard", "prompt_id": "h0", "turn": 0, "text": ODD, "tokens": 3}
    progress.write_text(json.dumps(line, ensure_ascii=False) + "\n", encoding="utf-8")
    assert len(progress.read_text(encoding="utf-8").splitlines()) == 4  # what splitlines would have cut it into
    assert gen.read_progress(progress) == {("arena_hard", "h0", 0): {"text": ODD, "tokens": 3}}


def _items():
    """Return items as benchmarks.load_benchmark_prompts gives them, with each benchmark's full count."""
    categories = ["writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"]
    items = [
        {"benchmark": "alpaca_eval", "prompt_id": f"alpaca_{i:04d}", "category": "c", "turns": [f"A{i}"]}
        for i in range(805)
    ]
    items += [{"benchmark": "arena_hard", "prompt_id": f"h{i}", "category": "c", "turns": ["H"]} for i in range(500)]
    return items + [
        {"benchmark": "mt_bench", "prompt_id": f"mt_{81 + i}", "category": categories[i // 10], "turns": ["P", "F"]}
        for i in range(80)
    ]


def _published(items):
    """Return a published generations.jsonl: one line per AlpacaEval and MT-Bench item, each reply holding ODD."""
    rows = [item | {"responses": [ODD] * len(item["turns"])} for item in items if item["benchmark"] != "arena_hard"]
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def _runnable(tmp_path, monkeypatch, model, published):
    """Load generate.py with stand-ins that serve ``published`` and record downloads, weights loaded and batches."""
    seen = {"downloads": [], "weights": [], "batches": []}

    def download(repo, filename, **kwargs):
        seen["downloads"].append((repo, filename, kwargs))
        (tmp_path / "published.jsonl").write_bytes(published)
        return str(tmp_path / "published.jsonl")

    def weights(name, revision):
        seen["weights"].append((name, revision))
        return "/weights"

    def fake_batch(model, tok, convs, setting, seed):
        seen["batches"].append((len(convs), setting, seed))
        return [{"text": "r", "tokens": 1, "finish": "stop", "prompt_tokens": 1, "special_tokens": 0}] * len(convs)

    stubs = {
        "load_dataset_pointer": lambda: {"repo": "auditdpo/train", "revision": "r1", "replies": REPLIES},
        "set_deterministic": lambda seed: None,
        "load_tokenizer": lambda path: types.SimpleNamespace(),
        "load_model": lambda path, fp32_weights: types.SimpleNamespace(config=types.SimpleNamespace(), eval=lambda: 0),
        "use_bf16": lambda: False,
        "write_json": lambda path, payload: path.write_text(json.dumps(payload), encoding="utf-8"),
    }
    tcfg, gen = _load_generate(tmp_path, monkeypatch, model, **stubs)
    monkeypatch.setattr(gen, "hf_hub_download", download)
    monkeypatch.setattr(gen, "_weights", weights)
    monkeypatch.setattr(gen, "generate_batch", fake_batch)
    return tcfg, gen, seen


def test_an_arena_hard_run_keeps_the_published_lines_byte_for_byte_and_generates_only_its_batches(
    tmp_path, monkeypatch
):
    items = _items()
    published = _published(items)
    tcfg, gen, seen = _runnable(tmp_path, monkeypatch, "qwen3-1.7b-arena-hard", published)
    gen.run_for_arm("full_dpo", 42, items)
    name = "qwen3-1.7b/full_dpo/seed42/generations.jsonl"
    assert seen["downloads"] == [("auditdpo/eval", name, {"repo_type": "dataset", "revision": "e" * 40})]  # no token
    revision = tcfg.MODELS["qwen3-1.7b"].dpo_model_revisions["full_dpo"]
    assert seen["weights"] == [("auditdpo/qwen3-1.7b-full-dpo", revision)]
    # Arena-Hard's 32 batches only, greedy with 4,096 new tokens, numbered 51-82 after AlpacaEval's 51, as in one run
    assert [seed for *_, seed in seen["batches"]] == list(range(42051, 42083))
    assert {setting for _, setting, _ in seen["batches"]} == {(0.0, 4096)}
    assert sum(n for n, *_ in seen["batches"]) == 500
    data = (tmp_path / "full_dpo" / "seed42" / "generations.jsonl").read_bytes()
    added = data.removeprefix(published).decode("utf-8").split("\n")
    assert data.startswith(published) and added[-1] == ""
    assert [json.loads(line)["benchmark"] for line in added[:-1]] == ["arena_hard"] * 500


def test_an_arena_hard_run_writes_its_own_summary_and_marker_naming_the_published_replies(tmp_path, monkeypatch):
    items = _items()
    _, gen, seen = _runnable(tmp_path, monkeypatch, "qwen3-1.7b-arena-hard", _published(items))
    gen.run_for_arm("audit_dpo", 42, items)
    folder = tmp_path / "audit_dpo" / "seed42"
    names = ["gen_summary_arena_hard.json", "generations.jsonl", "generations_done_arena_hard.json"]
    assert sorted(p.name for p in folder.iterdir()) == [*names, "replies.partial.jsonl"]
    summary = json.loads((folder / "gen_summary_arena_hard.json").read_text(encoding="utf-8"))
    assert summary["benchmarks"] == ["arena_hard"] and summary["extends"] == REPLIES
    assert summary["arena_hard"]["n"] == 500 and not {"alpaca_eval", "mt_bench"} & set(summary)  # the new rows only
    assert json.loads((folder / "generations_done_arena_hard.json").read_text(encoding="utf-8"))["n_prompts"] == 500
    gen.run_for_arm("audit_dpo", 42, items)  # a finished run is skipped before anything is downloaded
    assert len(seen["downloads"]) == len(seen["weights"]) == 1


def test_a_published_file_with_a_missing_extra_or_arena_hard_line_stops_before_the_weights_load(tmp_path, monkeypatch):
    items = _items()
    lines = _published(items).decode("utf-8").split("\n")[:-1]
    arena = json.dumps(items[805] | {"responses": ["r"]})
    wrong = {
        "'alpaca_eval': 804": lines[1:],
        "'alpaca_eval': 806": [lines[0], *lines],
        "'arena_hard': 1": [*lines, arena],
    }
    cases = {found: "".join(line + "\n" for line in kept).encode("utf-8") for found, kept in wrong.items()}
    cases["'mt_bench': 79"] = _published(items)[:-1]  # its last line has no newline, so the new rows would join it
    for found, published in cases.items():
        _, gen, seen = _runnable(tmp_path, monkeypatch, "qwen3-1.7b-arena-hard", published)
        with pytest.raises(SystemExit, match=rf"auditdpo/eval@e{{40}} qwen3-1.7b/full_dpo/seed42/\S+ has .*{found}"):
            gen.run_for_arm("full_dpo", 42, items)
        assert seen["weights"] == [] and not (tmp_path / "full_dpo").exists()


def test_the_base_configuration_still_writes_gen_summary_json_and_downloads_no_replies(tmp_path, monkeypatch):
    items = [
        {"benchmark": "alpaca_eval", "prompt_id": "alpaca_0000", "category": "c", "turns": ["A"]},
        {"benchmark": "arena_hard", "prompt_id": "h0", "category": "c", "turns": ["H"]},
        {"benchmark": "mt_bench", "prompt_id": "mt_81", "category": "writing", "turns": ["P", "F"]},
    ]
    _, gen, seen = _runnable(tmp_path, monkeypatch, "qwen3-1.7b", b"")
    gen.run_for_arm("full_dpo", 42, items)
    folder = tmp_path / "full_dpo" / "seed42"
    names = ["gen_summary.json", "generations.jsonl", "generations_done.json", "replies.partial.jsonl"]
    assert sorted(p.name for p in folder.iterdir()) == names and seen["downloads"] == []
    lines = (folder / "generations.jsonl").read_text(encoding="utf-8").split("\n")
    assert [json.loads(line)["prompt_id"] for line in lines[:-1]] == ["alpaca_0000", "mt_81"] and lines[-1] == ""
    summary = json.loads((folder / "gen_summary.json").read_text(encoding="utf-8"))
    fields = ["arm", "seed", "model", "revision", "decoding", "benchmarks", "device", "elapsed_s"]
    assert list(summary) == [*fields, "alpaca_eval", "mt_bench"]  # as before: no "extends"
    assert summary["benchmarks"] == ["alpaca_eval", "mt_bench"]
