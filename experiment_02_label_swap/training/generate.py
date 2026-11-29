"""Batched benchmark generation (AlpacaEval 2.0, Arena-Hard-Auto, MT-Bench) from trained Experiment 2 checkpoints."""

import gc
import json
import logging
import time
from pathlib import Path

import common
import config
import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import PreTrainedModel, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

GEN_BATCH_SIZE = 32
GEN_MAX_NEW_TOKENS = 1024


def load_benchmark_prompts() -> list[dict[str, object]]:
    """Load AlpacaEval 2.0 (805), Arena-Hard-Auto (500), and MT-Bench (80 x 2 turns) into a uniform list."""
    items: list[dict[str, object]] = []
    alpaca_path = hf_hub_download("tatsu-lab/alpaca_eval", "alpaca_eval.json", repo_type="dataset")
    alpaca = json.loads(Path(alpaca_path).read_text(encoding="utf-8"))
    for i, row in enumerate(alpaca):
        items.append(
            {
                "benchmark": "alpaca_eval",
                "prompt_id": f"alpaca_{i:04d}",
                "category": str(row.get("dataset", "")),
                "turns": [str(row["instruction"])],
            }
        )
    arena = load_dataset("lmarena-ai/arena-hard-auto-v0.1", split="train")
    for row in arena:
        turns = [str(t["content"]) for t in row["turns"]]
        items.append(
            {
                "benchmark": "arena_hard",
                "prompt_id": str(row["question_id"]),
                "category": str(row.get("cluster", row.get("category", ""))),
                "turns": turns,
            }
        )
    mt = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
    for i, row in enumerate(mt):
        pid = str(row.get("prompt_id", f"mt_{i:03d}"))
        items.append(
            {
                "benchmark": "mt_bench",
                "prompt_id": pid,
                "category": str(row.get("category", "")),
                "turns": [str(t) for t in row["prompt"]],
            }
        )
    return items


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


def _eos_token_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """Return all stop token ids (tokenizer eos_token_id plus ChatML <|im_end|> when present)."""
    ids: list[int] = []
    for candidate in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")):
        if isinstance(candidate, int) and candidate >= 0 and candidate not in ids:
            ids.append(candidate)
    return ids


@torch.inference_mode()
def generate_batch(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    conversations: list[list[dict[str, str]]],
) -> tuple[list[str], list[int]]:
    """Generate deterministic greedy replies for a batch of conversations and return (texts, token_counts)."""
    prompts = _render_chats(tokenizer, conversations)
    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=config.MAX_LENGTH)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    prompt_len = enc["input_ids"].shape[1]
    eos_ids = _eos_token_ids(tokenizer)
    pad_id = int(tokenizer.pad_token_id or tokenizer.eos_token_id or 0)
    out = model.generate(
        **enc,
        max_new_tokens=GEN_MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=pad_id,
        eos_token_id=eos_ids or tokenizer.eos_token_id,
    )
    gen_ids = out[:, prompt_len:]
    stop_set = set(eos_ids) | {pad_id}
    texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
    tok_counts: list[int] = []
    for seq in gen_ids.detach().cpu().tolist():
        valid = [t for t in seq if t not in stop_set]
        tok_counts.append(len(valid))
    return texts, tok_counts


def _run_turn_one(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, items: list[dict[str, object]]
) -> tuple[list[list[str]], list[list[int]]]:
    """Generate Turn-1 replies for every benchmark item in batches."""
    responses: list[list[str]] = [[] for _ in items]
    tok_counts: list[list[int]] = [[] for _ in items]
    for start in range(0, len(items), GEN_BATCH_SIZE):
        batch = items[start : start + GEN_BATCH_SIZE]
        convs = [[{"role": "user", "content": str(it["turns"][0])}] for it in batch]
        texts, counts = generate_batch(model, tokenizer, convs)
        for offset, (txt, cnt) in enumerate(zip(texts, counts, strict=True)):
            responses[start + offset].append(txt)
            tok_counts[start + offset].append(cnt)
    return responses, tok_counts


def _run_turn_two(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    items: list[dict[str, object]],
    responses: list[list[str]],
    tok_counts: list[list[int]],
) -> None:
    """Generate Turn-2 replies for multi-turn (MT-Bench) items conditioned on Turn-1 outputs."""
    mt_indices = [i for i, it in enumerate(items) if len(it["turns"]) > 1]
    for start in range(0, len(mt_indices), GEN_BATCH_SIZE):
        idx_batch = mt_indices[start : start + GEN_BATCH_SIZE]
        convs = [
            [
                {"role": "user", "content": str(items[i]["turns"][0])},
                {"role": "assistant", "content": responses[i][0]},
                {"role": "user", "content": str(items[i]["turns"][1])},
            ]
            for i in idx_batch
        ]
        texts, counts = generate_batch(model, tokenizer, convs)
        for i, txt, cnt in zip(idx_batch, texts, counts, strict=True):
            responses[i].append(txt)
            tok_counts[i].append(cnt)


def generate_for_items(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, items: list[dict[str, object]]
) -> list[dict[str, object]]:
    """Run turn-1 (all benchmarks) and turn-2 (MT-Bench) batched generation for one checkpoint."""
    responses, tok_counts = _run_turn_one(model, tokenizer, items)
    _run_turn_two(model, tokenizer, items, responses, tok_counts)
    return [
        {
            **it,
            "responses": responses[i],
            "response_tokens": tok_counts[i],
            "response_chars": [len(r) for r in responses[i]],
            "total_tokens": sum(tok_counts[i]),
            "total_chars": sum(len(r) for r in responses[i]),
        }
        for i, it in enumerate(items)
    ]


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
        }
    return summary


def run_for_arm(arm: str, seed: int, items: list[dict[str, object]]) -> None:
    """Generate benchmark replies for one finished checkpoint and write generations.jsonl and gen_summary.json."""
    folder = common.run_dir(arm, seed)
    model_dir = folder / "model"
    marker = folder / "generations_done.json"
    if marker.exists() or not model_dir.is_dir():
        return
    t0 = time.monotonic()
    common.set_deterministic(seed)
    tokenizer = common.load_tokenizer(str(model_dir))
    tokenizer.padding_side = "left"
    model = common.load_model(str(model_dir))
    model.config.use_cache = True
    model.eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
    logger.info("generate %s seed%s: generating %s benchmark prompts", arm, seed, len(items))
    rows = generate_for_items(model, tokenizer, items)
    with (folder / "generations.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = summarize_generations(rows)
    elapsed_s = round(time.monotonic() - t0, 1)
    common.write_json(folder / "gen_summary.json", {"arm": arm, "seed": seed, "elapsed_s": elapsed_s, **summary})
    common.write_json(marker, {"arm": arm, "seed": seed, "n_prompts": len(rows), "elapsed_s": elapsed_s})
    logger.info("generate %s seed%s: done in %.1fs", arm, seed, elapsed_s)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    """Generate benchmark responses for SFT and every trained DPO arm."""
    pointer = common.load_dataset_pointer()
    arms = ["sft", *list(pointer["methods"])]
    items = load_benchmark_prompts()
    logger.info("loaded %s benchmark prompts across AlpacaEval, Arena-Hard, and MT-Bench", len(items))
    for seed in config.SEEDS:
        for arm in arms:
            run_for_arm(arm, seed, items)


if __name__ == "__main__":
    common.setup_logging()
    main()
