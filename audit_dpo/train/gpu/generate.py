"""Batched benchmark generation (AlpacaEval 2.0, Arena-Hard-Auto, MT-Bench) from the trained checkpoints."""

import collections
import gc
import json
import logging
import sys
import time
from pathlib import Path

import benchmarks
import common
import config
import numpy as np
import publish_dpo
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import PreTrainedModel, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


def _render_chats(tokenizer: PreTrainedTokenizerBase, conversations: list[list[dict[str, str]]]) -> list[str]:
    """Render conversations with add_generation_prompt=True and thinking disabled."""
    rendered: list[str] = []
    for conv in conversations:
        try:
            text = tokenizer.apply_chat_template(
                conv, tokenize=False, add_generation_prompt=True, enable_thinking=config.ENABLE_THINKING
            )
        except TypeError:
            text = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        rendered.append(text)
    return rendered


@torch.inference_mode()
def generate_batch(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    conversations: list[list[dict[str, str]]],
    setting: tuple[float, int],
    seed: int,
) -> list[dict[str, object]]:
    """Generate a batch at one (temperature, max new tokens): each reply's text, tokens, ending, prompt, special tokens."""
    temperature, max_new_tokens = setting
    enc = tokenizer(_render_chats(tokenizer, conversations), return_tensors="pt", padding=True)
    prompt_tokens = enc["attention_mask"].sum(dim=1).tolist()
    if max(prompt_tokens) + max_new_tokens > model.config.max_position_embeddings:
        raise SystemExit(f"generate: a {max(prompt_tokens)}-token prompt plus {max_new_tokens} new tokens is too long")
    enc = {k: v.to(model.device) for k, v in enc.items()}
    stop_ids = common.stop_token_ids(tokenizer)
    torch.manual_seed(seed)  # seeded per batch, so a resumed run samples what an unbroken one would
    sampled = temperature >= 1e-4  # FastChat's rule
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=sampled,
        temperature=temperature if sampled else None,
        top_p=config.GEN_TOP_P if sampled else None,
        top_k=config.GEN_TOP_K if sampled else None,
        pad_token_id=int(tokenizer.pad_token_id),
        eos_token_id=stop_ids,
    )
    return decode_replies(tokenizer, out[:, enc["input_ids"].shape[1] :].tolist(), prompt_tokens, stop_ids)


def decode_replies(
    tokenizer: PreTrainedTokenizerBase, sequences: list[list[int]], prompt_tokens: list[int], stop_ids: list[int]
) -> list[dict[str, object]]:
    """Cut each generated sequence at its first stop token and decode it, stripped as FastChat and AlpacaEval do."""
    special = set(tokenizer.all_special_ids)
    replies: list[dict[str, object]] = []
    for seq, n_prompt in zip(sequences, prompt_tokens, strict=True):
        kept, finish = benchmarks.cut_at_stop(seq, set(stop_ids))
        replies.append(
            {
                "text": tokenizer.decode(kept, skip_special_tokens=True).strip(),
                "tokens": len(kept),
                "finish": finish,
                "prompt_tokens": int(n_prompt),
                "special_tokens": sum(token in special for token in kept),
            }
        )
    return replies


def setting(item: dict[str, object]) -> tuple[float, int]:
    """Return an item's decoding: its benchmark's (or MT-Bench category's) temperature, and its benchmark's token cap."""
    bench = str(item["benchmark"])
    temperature = (
        config.MT_BENCH_TEMPERATURES[str(item["category"])] if bench == "mt_bench" else config.GEN_TEMPERATURE[bench]
    )
    return temperature, config.GEN_MAX_NEW_TOKENS[bench]


def batches(items: list[dict[str, object]]) -> list[tuple[int, list[int]]]:
    """Return every batch as (turn, item indices): turn 1, then turn 2, each batch one decoding setting, in order."""
    found: list[tuple[int, list[int]]] = []
    for turn in (0, 1):
        groups: dict[tuple[float, int], list[int]] = {}
        for i, item in enumerate(items):
            if len(item["turns"]) > turn:
                groups.setdefault(setting(item), []).append(i)
        size = config.GEN_BATCH_SIZE
        found += [(turn, group[s : s + size]) for group in groups.values() for s in range(0, len(group), size)]
    return found


def conversation(item: dict[str, object], turn: int, first_reply: str) -> list[dict[str, str]]:
    """Return one item's chat for a turn: its question, or its first exchange (the model's own reply) and follow-up."""
    if turn == 0:
        return [{"role": "user", "content": str(item["turns"][0])}]
    return [
        {"role": "user", "content": str(item["turns"][0])},
        {"role": "assistant", "content": first_reply},
        {"role": "user", "content": str(item["turns"][1])},
    ]


def read_progress(path: Path | None) -> dict[tuple[str, str, int], dict[str, object]]:
    """Return the replies a stopped run saved, by benchmark, prompt id and turn; a line a crash tore is skipped."""
    saved: dict[tuple[str, str, int], dict[str, object]] = {}
    text = path.read_text(encoding="utf-8", errors="replace") if path is not None and path.exists() else ""
    # Not str.splitlines: json.dumps leaves U+2028, U+2029 and U+0085 in a reply raw, and splitlines splits on them.
    for line in text.split("\n"):
        try:
            reply = json.loads(line)
        except json.JSONDecodeError:
            continue
        saved[(reply.pop("benchmark"), reply.pop("prompt_id"), reply.pop("turn"))] = reply
    return saved


def generate_for_items(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    items: list[dict[str, object]],
    progress: Path | None = None,
    seed: int = 0,
) -> list[dict[str, object]]:
    """Generate every item's replies batch by batch, appending each batch to progress, and skip the batches saved."""
    saved = read_progress(progress)
    for number, (turn, batch) in enumerate(batches(items)):  # numbered over every benchmark, generated or not
        keys = [(str(items[i]["benchmark"]), str(items[i]["prompt_id"]), turn) for i in batch]
        if keys[0][0] not in config.GEN_BENCHMARKS or all(key in saved for key in keys):
            continue
        first = [str(saved[(*key[:2], 0)]["text"]) if turn else "" for key in keys]
        convs = [conversation(items[i], turn, reply) for i, reply in zip(batch, first, strict=True)]
        replies = generate_batch(model, tokenizer, convs, setting(items[batch[0]]), 1000 * seed + number)
        saved |= dict(zip(keys, replies, strict=True))
        if progress is not None:
            if progress.exists() and progress.stat().st_size and not progress.read_bytes().endswith(b"\n"):
                with progress.open("a", encoding="utf-8") as handle:  # end a line a crash tore before appending
                    handle.write("\n")
            with progress.open("a", encoding="utf-8") as handle:
                for key, reply in zip(keys, replies, strict=True):
                    line = {"benchmark": key[0], "prompt_id": key[1], "turn": key[2], **reply}
                    handle.write(json.dumps(line, ensure_ascii=False) + "\n")
    return [row(item, saved) for item in items if item["benchmark"] in config.GEN_BENCHMARKS]


def row(item: dict[str, object], saved: dict[tuple[str, str, int], dict[str, object]]) -> dict[str, object]:
    """Return one item with its replies, their tokens, why each ended, prompt lengths, special tokens and lengths."""
    turns = [saved[(str(item["benchmark"]), str(item["prompt_id"]), turn)] for turn in range(len(item["turns"]))]
    texts = [str(r["text"]) for r in turns]
    return {
        **item,
        "responses": texts,
        "response_tokens": [r["tokens"] for r in turns],
        "finish_reasons": [r["finish"] for r in turns],
        "prompt_tokens": [r["prompt_tokens"] for r in turns],
        "special_tokens": [r["special_tokens"] for r in turns],
        "response_chars": [len(text) for text in texts],
        "total_tokens": sum(int(r["tokens"]) for r in turns),
        "total_chars": sum(len(text) for text in texts),
    }


def summarize_generations(rows: list[dict[str, object]]) -> dict[str, object]:
    """Return mean and std of response tokens and chars per benchmark for quality-verbosity Pareto plots."""
    by_bench: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_bench.setdefault(str(row["benchmark"]), []).append(row)
    summary: dict[str, object] = {}
    for bench, group in sorted(by_bench.items()):
        toks = np.array([int(r["total_tokens"]) for r in group], dtype=np.float64)
        chars = np.array([int(r["total_chars"]) for r in group], dtype=np.float64)
        summary[bench] = {
            "n": len(group),
            "mean_tokens": round(float(toks.mean()), 2),
            "std_tokens": round(float(toks.std()), 2),
            "mean_chars": round(float(chars.mean()), 2),
            "std_chars": round(float(chars.std()), 2),
            "share_hit_cap": round(float(np.mean([f == "length" for r in group for f in r["finish_reasons"]])), 4),
        }
    return summary


def _model_source(arm: str, seed: int) -> tuple[str, str | None]:
    """Return the checkpoint to generate from: the local run, else the pinned published model; stop otherwise."""
    local = common.run_dir(arm, seed) / "model"
    if local.is_dir():
        return str(local), None
    if arm == "sft" and config.SFT_MODEL_REPO:
        return config.SFT_MODEL_REPO, config.SFT_MODEL_REVISION or None
    if arm in config.DPO_MODEL_REVISIONS:
        return publish_dpo.repo_id_for_arm(arm), config.DPO_MODEL_REVISIONS[arm]
    raise SystemExit(f"generate: no trained model for {arm} seed{seed} at {local}, and none pinned in config.py")


def _recorded_source(folder: Path, name: str, revision: str | None) -> tuple[str, str | None]:
    """Return the checkpoint gen_summary.json names: a local run's published repo and commit once dpo.py uploaded it."""
    published = folder / "published.json"
    if revision is not None or not published.is_file():
        return name, revision
    record = json.loads(published.read_text(encoding="utf-8"))
    return str(record["repo"]), str(record["revision"])


def _weights(name: str, revision: str | None) -> str:
    """Return a local folder holding the checkpoint, downloading a pinned published one."""
    if revision is None:
        return name
    token_file = Path(config.HF_TOKEN_FILE)
    token = (token_file.read_text(encoding="utf-8").strip() if token_file.exists() else "") or None
    return snapshot_download(name, revision=revision, token=token)


def published_lines(arm: str, seed: int) -> bytes:
    """Return a run's published generations.jsonl as it is; stop unless it holds exactly the other benchmarks' items."""
    replies = common.load_dataset_pointer()["replies"]
    name = f"{config.MODEL_SLUG}/{arm}/seed{seed}/generations.jsonl"
    data = Path(hf_hub_download(replies["repo"], name, repo_type="dataset", revision=replies["revision"])).read_bytes()
    # Split on "\n" only, as read_progress; a last line without its newline is not counted, so it stops here too.
    found = dict(collections.Counter(json.loads(line)["benchmark"] for line in data.decode("utf-8").split("\n")[:-1]))
    expected = {bench: n for bench, n in benchmarks.EXPECTED.items() if bench not in config.GEN_BENCHMARKS}
    if found != expected:
        where = f"{replies['repo']}@{replies['revision']} {name}"
        raise SystemExit(f"generate: {where} has {found} lines by benchmark, not {expected}; nothing generated")
    return data


def _source_info(arm: str, seed: int, folder: Path, name: str, revision: str | None) -> dict[str, object]:
    """Return what a summary records first: the run, the checkpoint that answered, its decoding and the device."""
    decoding = {"temperature": config.GEN_TEMPERATURE, "mt_bench_temperatures": config.MT_BENCH_TEMPERATURES}
    decoding |= {"max_new_tokens": config.GEN_MAX_NEW_TOKENS, "top_p": config.GEN_TOP_P, "top_k": config.GEN_TOP_K}
    decoding["batch_size"] = config.GEN_BATCH_SIZE  # with the seed, it fixes each batch's sampling and padding
    recorded, recorded_revision = _recorded_source(folder, name, revision)
    info = {"arm": arm, "seed": seed, "model": recorded, "revision": recorded_revision, "decoding": decoding}
    info["benchmarks"] = list(config.GEN_BENCHMARKS)
    info["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if config.EXTENDS_PUBLISHED:
        info["extends"] = common.load_dataset_pointer()["replies"]
    return info


def run_for_arm(arm: str, seed: int, items: list[dict[str, object]]) -> None:
    """Generate one checkpoint's replies to GEN_BENCHMARKS; write generations.jsonl, its summary and its marker."""
    folder = common.run_dir(arm, seed)
    # Extending a published run, its marker and summary are its own, so the published run's gen_summary.json stays.
    suffix = "_" + "_".join(config.GEN_BENCHMARKS) if config.EXTENDS_PUBLISHED else ""
    marker = folder / f"generations_done{suffix}.json"
    if marker.exists():
        return
    published = published_lines(arm, seed) if config.EXTENDS_PUBLISHED else b""  # a wrong file stops before the weights
    name, revision = _model_source(arm, seed)
    t0 = time.monotonic()
    common.set_deterministic(seed)
    weights = _weights(name, revision)
    tokenizer = common.load_tokenizer(weights)
    tokenizer.padding_side = "left"
    # DPO's weights are fp32 and its updates mostly smaller than bf16's rounding step: generate with the numerics
    # validation used (fp32 weights, bf16 autocast), not with weights rounded to bf16.
    model = common.load_model(weights, fp32_weights=True)
    model.config.use_cache = True
    model.eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
    folder.mkdir(parents=True, exist_ok=True)
    progress = folder / "replies.partial.jsonl"  # each finished batch, so a stopped or extended run resumes
    logger.info("generate %s seed%s: generating %s benchmark prompts", arm, seed, len(items))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=common.use_bf16()):
        rows = generate_for_items(model, tokenizer, items, progress, seed)
    new = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    (folder / "generations.jsonl").write_bytes(published + new)  # bytes: the published lines stay as they are on any OS
    summary = summarize_generations(rows)
    elapsed_s = round(time.monotonic() - t0, 1)
    source_info = _source_info(arm, seed, folder, name, revision)
    common.write_json(folder / f"gen_summary{suffix}.json", {**source_info, "elapsed_s": elapsed_s, **summary})
    common.write_json(marker, {"arm": arm, "seed": seed, "n_prompts": len(rows), "elapsed_s": elapsed_s})
    logger.info("generate %s seed%s: done in %.1fs", arm, seed, elapsed_s)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    """Generate benchmark replies for the arms named after the model (generate.py qwen3-1.7b sft full_dpo), or all."""
    pointer = common.load_dataset_pointer()
    arms = ["sft", *common.model_methods(pointer)]
    named = [arg for arg in sys.argv[1:] if arg not in config.MODELS]
    if unknown := sorted(set(named) - set(arms)):
        raise SystemExit(f"generate: unknown arms {unknown}; choose from {arms}")
    items = benchmarks.load_benchmark_prompts()
    logger.info("loaded %s benchmark prompts across AlpacaEval, Arena-Hard, and MT-Bench", len(items))
    for seed in config.SEEDS:
        for arm in named or arms:
            run_for_arm(arm, seed, items)


if __name__ == "__main__":
    common.setup_logging()
    main()
